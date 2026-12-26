//! Work spread over several threads, with results that do not depend on them.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// More threads than this hardly help, as memory becomes the limit.
const MAX_THREADS: usize = 16;

/// How many threads are worth using.
pub(crate) fn threads() -> usize {
	thread::available_parallelism().map_or(1, usize::from).min(MAX_THREADS)
}

/// Applies a function to all items. The results are in the order of the items.
///
/// Every thread takes `grain` items at a time. If there are not more than that, or
/// where there are no threads, as in WebAssembly, everything happens in this one.
pub(crate) fn map<T: Sync, R: Send>(items: &[T], grain: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
	let parts: Vec<&[T]> = items.chunks(grain).collect();
	let threads = if parts.len() > 1 { threads().min(parts.len()) } else { 1 };
	if threads == 1 {
		return items.iter().map(f).collect();
	}
	let next = AtomicUsize::new(0);
	let work = || {
		let mut done = Vec::new();
		loop {
			let number = next.fetch_add(1, Ordering::Relaxed);
			let Some(part) = parts.get(number) else { return done };
			done.push((number, part.iter().map(&f).collect::<Vec<R>>()));
		}
	};
	let mut results = thread::scope(|scope| {
		let others: Vec<_> = (1..threads).map(|_| scope.spawn(work)).collect();
		let mut results = work();
		for other in others {
			match other.join() {
				Ok(done) => results.extend(done),
				Err(panic) => std::panic::resume_unwind(panic),
			}
		}
		results
	});
	results.sort_unstable_by_key(|r| r.0);
	results.into_iter().flat_map(|r| r.1).collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn results_keep_the_order_of_the_items() {
		let items: Vec<u32> = (0..1000).collect();
		let expected: Vec<u32> = items.iter().map(|i| i * i).collect();
		for grain in [1, 7, 999, 1000, 5000] {
			assert_eq!(map(&items, grain, |i| i * i), expected);
		}
		assert_eq!(map(&[], 3, |i: &u32| *i), []);
	}
}
