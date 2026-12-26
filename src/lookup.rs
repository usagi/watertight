//! Hash tables for small keys of integers.
//!
//! Only for looking things up: the order in which they are traversed must never matter.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

pub(crate) type Lookup<K, V> = HashMap<K, V, BuildHasherDefault<Mixer>>;
pub(crate) type Known<K> = HashSet<K, BuildHasherDefault<Mixer>>;

/// Much faster than the default, which protects against keys chosen to collide.
#[derive(Default)]
pub(crate) struct Mixer(u64);

impl Hasher for Mixer {
	fn finish(&self) -> u64 {
		// The table uses the lowest and the highest bits, but multiplying mixes upwards only.
		self.0 ^ self.0 >> 32
	}

	fn write(&mut self, bytes: &[u8]) {
		for &b in bytes {
			self.write_u32(u32::from(b));
		}
	}

	fn write_u32(&mut self, x: u32) {
		self.0 = (self.0.rotate_left(23) ^ u64::from(x)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
	}

	fn write_i32(&mut self, x: i32) {
		self.write_u32(x.cast_unsigned());
	}

	/// The lengths of arrays, which are always the same.
	fn write_usize(&mut self, _: usize) {}
}
