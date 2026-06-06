use scifluid_core::{Float, Vec3};

/// Structure-of-Arrays particle storage with free-list allocation.
pub struct ParticlePool<T: Float> {
    pub pos: Vec<Vec3<T>>,
    pub vel: Vec<Vec3<T>>,
    pub age: Vec<T>,
    pub lifetime: Vec<T>,
    pub color: Vec<[T; 4]>,
    pub size: Vec<T>,
    pub mass: Vec<T>,
    pub alive: Vec<bool>,
    pub alive_count: usize,
    pub capacity: usize,
}

impl<T: Float> ParticlePool<T> {
    /// Create a new pool with preallocated storage.
    pub fn new(capacity: usize) -> Self {
        Self {
            pos: vec![Vec3::zero(); capacity],
            vel: vec![Vec3::zero(); capacity],
            age: vec![T::ZERO; capacity],
            lifetime: vec![T::ONE; capacity],
            color: vec![[T::ONE, T::ONE, T::ONE, T::ONE]; capacity],
            size: vec![T::ONE; capacity],
            mass: vec![T::ONE; capacity],
            alive: vec![false; capacity],
            alive_count: 0,
            capacity,
        }
    }

    /// Find the first dead particle slot and activate it, or extend storage.
    /// Returns the index of the newly allocated particle.
    pub fn allocate(&mut self) -> Option<usize> {
        // Search for a dead slot
        for i in 0..self.alive.len() {
            if !self.alive[i] {
                self.alive[i] = true;
                self.alive_count += 1;
                // Reset particle state
                self.pos[i] = Vec3::zero();
                self.vel[i] = Vec3::zero();
                self.age[i] = T::ZERO;
                self.lifetime[i] = T::ONE;
                self.color[i] = [T::ONE, T::ONE, T::ONE, T::ONE];
                self.size[i] = T::ONE;
                self.mass[i] = T::ONE;
                return Some(i);
            }
        }
        // If we haven't reached capacity, extend
        if self.alive.len() < self.capacity {
            let idx = self.alive.len();
            self.pos.push(Vec3::zero());
            self.vel.push(Vec3::zero());
            self.age.push(T::ZERO);
            self.lifetime.push(T::ONE);
            self.color.push([T::ONE, T::ONE, T::ONE, T::ONE]);
            self.size.push(T::ONE);
            self.mass.push(T::ONE);
            self.alive.push(true);
            self.alive_count += 1;
            return Some(idx);
        }
        None
    }

    /// Mark a particle as dead.
    pub fn kill(&mut self, idx: usize) {
        if idx < self.alive.len() && self.alive[idx] {
            self.alive[idx] = false;
            self.alive_count -= 1;
        }
    }

    /// Compact alive particles to the front of the arrays.
    pub fn compact(&mut self) {
        let mut write = 0;
        for read in 0..self.alive.len() {
            if self.alive[read] {
                if write != read {
                    self.pos[write] = self.pos[read];
                    self.vel[write] = self.vel[read];
                    self.age[write] = self.age[read];
                    self.lifetime[write] = self.lifetime[read];
                    self.color[write] = self.color[read];
                    self.size[write] = self.size[read];
                    self.mass[write] = self.mass[read];
                    self.alive[write] = true;
                    self.alive[read] = false;
                }
                write += 1;
            }
        }
        // Truncate to alive_count + some headroom (keep capacity)
        let len = self.alive.len();
        for i in write..len {
            self.alive[i] = false;
        }
    }

    /// Check whether a particle at a given index is alive.
    pub fn is_alive(&self, idx: usize) -> bool {
        idx < self.alive.len() && self.alive[idx]
    }

    /// Total number of slots currently allocated (alive or dead).
    pub fn len(&self) -> usize {
        self.alive.len()
    }

    /// Whether the pool has zero allocated slots.
    pub fn is_empty(&self) -> bool {
        self.alive.len() == 0
    }
}
