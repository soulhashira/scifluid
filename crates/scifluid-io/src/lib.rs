//! VTK point cloud export for particle data visualization in ParaView.
//!
//! This crate provides functions to write particle positions (and optional
//! per-particle scalar/vector data) to VTK XML PolyData files (`.vtp`).

use scifluid_core::Vec3;
use std::path::Path;

use vtkio::model::{
    Attribute, Attributes, ByteOrder, DataSet, IOBuffer, PolyDataPiece, Version, VertexNumbers, Vtk,
};

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors that can occur during VTK export.
#[derive(thiserror::Error, Debug)]
pub enum VtkError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("VTK write error: {0}")]
    Vtk(String),

    #[error("Data length mismatch: expected {expected} points, got {actual} in field '{field}'")]
    LengthMismatch {
        expected: usize,
        actual: usize,
        field: String,
    },
}

// ---------------------------------------------------------------------------
// Public field descriptors
// ---------------------------------------------------------------------------

/// Per-particle scalar field for VTK export.
pub struct ScalarField<'a> {
    pub name: &'a str,
    pub data: &'a [f64],
}

/// Per-particle vector field for VTK export.
pub struct VectorField<'a> {
    pub name: &'a str,
    pub data: &'a [Vec3<f64>],
}

// ---------------------------------------------------------------------------
// Core write function
// ---------------------------------------------------------------------------

/// Write particle positions to a VTK XML PolyData file (`.vtp`).
///
/// Each particle is stored as a single vertex. Optional scalar and vector
/// fields are attached as point data attributes, making them visible in
/// ParaView.
///
/// # Errors
///
/// Returns [`VtkError::LengthMismatch`] if any field slice length does not
/// match the number of positions, or [`VtkError::Vtk`] / [`VtkError::Io`] on
/// write failures.
pub fn write_vtk_points(
    path: &Path,
    positions: &[Vec3<f64>],
    scalars: &[ScalarField<'_>],
    vectors: &[VectorField<'_>],
) -> Result<(), VtkError> {
    let n = positions.len();

    // --- Validate field lengths -------------------------------------------
    for sf in scalars {
        if sf.data.len() != n {
            return Err(VtkError::LengthMismatch {
                expected: n,
                actual: sf.data.len(),
                field: sf.name.to_string(),
            });
        }
    }
    for vf in vectors {
        if vf.data.len() != n {
            return Err(VtkError::LengthMismatch {
                expected: n,
                actual: vf.data.len(),
                field: vf.name.to_string(),
            });
        }
    }

    // --- Flatten positions into [x0, y0, z0, x1, y1, z1, ...] ------------
    let mut points_flat: Vec<f64> = Vec::with_capacity(n * 3);
    for p in positions {
        points_flat.push(p.x);
        points_flat.push(p.y);
        points_flat.push(p.z);
    }

    // --- Build vertex topology (each particle = 1 vertex) ----------------
    let verts = if n > 0 {
        Some(VertexNumbers::XML {
            connectivity: (0..n as u64).collect(),
            offsets: (1..=n as u64).collect(),
        })
    } else {
        None
    };

    // --- Build point data attributes -------------------------------------
    let mut point_attrs: Vec<Attribute> = Vec::new();

    for sf in scalars {
        let attr = Attribute::scalars(sf.name, 1).with_data(IOBuffer::F64(sf.data.to_vec()));
        point_attrs.push(attr);
    }

    for vf in vectors {
        let mut flat: Vec<f64> = Vec::with_capacity(vf.data.len() * 3);
        for v in vf.data {
            flat.push(v.x);
            flat.push(v.y);
            flat.push(v.z);
        }
        let attr = Attribute::vectors(vf.name).with_data(IOBuffer::F64(flat));
        point_attrs.push(attr);
    }

    // --- Assemble VTK model ----------------------------------------------
    let vtk = Vtk {
        version: Version::new((4, 2)),
        title: String::new(),
        byte_order: ByteOrder::BigEndian,
        file_path: None,
        data: DataSet::inline(PolyDataPiece {
            points: IOBuffer::F64(points_flat),
            verts,
            data: Attributes {
                point: point_attrs,
                cell: vec![],
            },
            ..Default::default()
        }),
    };

    // --- Write to file ---------------------------------------------------
    vtk.export(path).map_err(|e| VtkError::Vtk(e.to_string()))?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Frame-numbered convenience wrapper
// ---------------------------------------------------------------------------

/// Write a frame with automatic numbering: `{prefix}_{frame:06}.vtp`
///
/// Creates the output file at `dir/{prefix}_{frame:06}.vtp`. The directory
/// must already exist.
pub fn write_vtk_frame(
    dir: &Path,
    prefix: &str,
    frame: usize,
    positions: &[Vec3<f64>],
    scalars: &[ScalarField<'_>],
    vectors: &[VectorField<'_>],
) -> Result<(), VtkError> {
    let filename = format!("{}_{:06}.vtp", prefix, frame);
    let path = dir.join(filename);
    write_vtk_points(&path, positions, scalars, vectors)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use scifluid_core::Vec3;
    use std::fs;
    use std::path::PathBuf;

    /// Create a unique temp directory for a test.
    fn test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("scifluid_io_test_{}", name));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("failed to create test dir");
        dir
    }

    /// Generate N particles on a simple grid.
    fn sample_positions(n: usize) -> Vec<Vec3<f64>> {
        (0..n)
            .map(|i| {
                let f = i as f64;
                Vec3::new(f * 0.1, f * 0.2, f * 0.3)
            })
            .collect()
    }

    #[test]
    fn write_positions_only() {
        let dir = test_dir("positions_only");
        let path = dir.join("particles.vtp");
        let positions = sample_positions(10);

        write_vtk_points(&path, &positions, &[], &[]).unwrap();

        assert!(path.exists(), "VTP file should be created");
        let metadata = fs::metadata(&path).unwrap();
        assert!(metadata.len() > 0, "VTP file should not be empty");
    }

    #[test]
    fn write_with_scalar_and_vector() {
        let dir = test_dir("scalar_vector");
        let path = dir.join("particles.vtp");
        let n = 10;
        let positions = sample_positions(n);

        let density: Vec<f64> = (0..n).map(|i| 1000.0 + i as f64).collect();
        let velocity: Vec<Vec3<f64>> = (0..n)
            .map(|i| {
                let f = i as f64;
                Vec3::new(f, -f, 0.5 * f)
            })
            .collect();

        let scalars = [ScalarField {
            name: "density",
            data: &density,
        }];
        let vectors = [VectorField {
            name: "velocity",
            data: &velocity,
        }];

        write_vtk_points(&path, &positions, &scalars, &vectors).unwrap();

        assert!(path.exists());
        let metadata = fs::metadata(&path).unwrap();
        assert!(metadata.len() > 0);
    }

    #[test]
    fn frame_numbering() {
        let dir = test_dir("frame_numbering");

        let positions = sample_positions(5);

        write_vtk_frame(&dir, "sim", 0, &positions, &[], &[]).unwrap();
        write_vtk_frame(&dir, "sim", 42, &positions, &[], &[]).unwrap();
        write_vtk_frame(&dir, "sim", 999999, &positions, &[], &[]).unwrap();

        assert!(dir.join("sim_000000.vtp").exists());
        assert!(dir.join("sim_000042.vtp").exists());
        assert!(dir.join("sim_999999.vtp").exists());
    }

    #[test]
    fn length_mismatch_scalar() {
        let dir = test_dir("mismatch_scalar");
        let path = dir.join("bad.vtp");
        let positions = sample_positions(10);

        let wrong_density = vec![1.0; 7]; // 7 != 10
        let scalars = [ScalarField {
            name: "density",
            data: &wrong_density,
        }];

        let result = write_vtk_points(&path, &positions, &scalars, &[]);
        assert!(result.is_err());

        match result.unwrap_err() {
            VtkError::LengthMismatch {
                expected,
                actual,
                field,
            } => {
                assert_eq!(expected, 10);
                assert_eq!(actual, 7);
                assert_eq!(field, "density");
            }
            other => panic!("expected LengthMismatch, got {:?}", other),
        }
    }

    #[test]
    fn length_mismatch_vector() {
        let dir = test_dir("mismatch_vector");
        let path = dir.join("bad.vtp");
        let positions = sample_positions(10);

        let wrong_vel = vec![Vec3::zero(); 3]; // 3 != 10
        let vectors = [VectorField {
            name: "velocity",
            data: &wrong_vel,
        }];

        let result = write_vtk_points(&path, &positions, &[], &vectors);
        assert!(result.is_err());

        match result.unwrap_err() {
            VtkError::LengthMismatch {
                expected,
                actual,
                field,
            } => {
                assert_eq!(expected, 10);
                assert_eq!(actual, 3);
                assert_eq!(field, "velocity");
            }
            other => panic!("expected LengthMismatch, got {:?}", other),
        }
    }

    #[test]
    fn write_empty_point_cloud() {
        let dir = test_dir("empty");
        let path = dir.join("empty.vtp");

        write_vtk_points(&path, &[], &[], &[]).unwrap();

        assert!(path.exists());
    }
}
