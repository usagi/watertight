//! Unrolling periodic surfaces into a single polygon.

use crate::FaceError;
use crate::face::Failure;
use crate::planar::{Loop, Node, Planar};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

/// A boundary segment that turns farther than this cannot be unrolled safely.
const MAX_UNROLL: f64 = 0.7 * PI;

/// Turns to add to the end of a step so that it becomes the short way round.
pub(crate) fn wrap(step: f64, edge: Option<usize>) -> Result<i32, Failure> {
	let turn = i32::from(step < -PI) - i32::from(step > PI);
	if (step + f64::from(turn) * TAU).abs() > MAX_UNROLL {
		return Err(Failure::Refine(edge.into_iter().collect(), FaceError::IntersectingBoundary));
	}
	Ok(turn)
}

/// Splits the way from `a` to `b` into equal pieces and returns the nodes between them.
pub(crate) fn divide_evenly(a: &Node, b: &Node, pieces: f64, mut node: impl FnMut([f64; 2]) -> Node) -> Vec<Node> {
	let ([ax, ay], [bx, by]) = (a.position(), b.position());
	let at = |i: usize| {
		let t = i as f64 / pieces;
		node([ax + (bx - ax) * t, ay + (by - ay) * t])
	};
	(1..pieces as usize).map(at).collect()
}

/// Cuts a band around a surface along existing vertices, so that it becomes a
/// single polygon. The band lies to the left of `lower`, which closes after the
/// turns `winding`, and of `upper`, which runs back.
///
/// The cut follows edges of a triangulation of several copies of the band, so
/// it cannot cross the boundary, even if holes are in the way. It starts at a
/// vertex accepted by `is_start`, and `divide` adds the vertices along it.
pub(crate) fn cut_open(
	lower: &Loop,
	upper: &Loop,
	holes: &[Loop],
	winding: [i32; 2],
	is_start: &dyn Fn(&Node) -> bool,
	divide: &mut dyn FnMut(&Node, &Node) -> Vec<Node>,
) -> Result<Loop, Failure> {
	let turns = |n: i32| [winding[0] * n, winding[1] * n];
	let mut band = Planar::default();
	let mut chains: Vec<(usize, Loop)> = Vec::new();
	for (owner, l) in [lower, upper].into_iter().chain(holes).enumerate() {
		let closing = [1, -1].get(owner).copied().unwrap_or(0);
		for copy in -2..=2 {
			let mut chain: Loop = l.iter().map(|&(n, e)| (n.shifted(turns(copy)), e)).collect();
			chain.push((l[0].0.shifted(turns(copy + closing)), None));
			chains.push((owner, chain));
		}
	}
	let mut nodes: BTreeMap<usize, (usize, Node)> = BTreeMap::new();
	// A flat rim is a single straight line here, and inserting into a triangulation
	// without any area takes linear time. One vertex of every chain avoids that.
	for (_, chain) in &chains {
		band.insert(chain[0].0, None)?;
	}
	for (owner, chain) in &chains {
		band.insert_loop(chain)?;
		for (node, _) in chain {
			nodes.insert(band.find(node)?.index(), (*owner, *node));
		}
	}
	for (_, chain) in &chains {
		for pair in chain.windows(2) {
			band.constrain(&pair[0].0, &pair[1].0, pair[0].1)?;
		}
	}
	let path = band.shortest_path(&nodes, is_start).ok_or(FaceError::NoCut)?;

	let mut cut: Vec<Node> = vec![path[0]];
	for pair in path.windows(2) {
		// Edges of holes are fixed.
		if !band.is_constraint(&pair[0], &pair[1]) {
			cut.extend(divide(&pair[0], &pair[1]));
		}
		cut.push(pair[1]);
	}

	let (first, last) = (cut[0], cut[cut.len() - 1]);
	let mut polygon = walk(lower, turns(1), first);
	polygon.extend(cut[..cut.len() - 1].iter().map(|n| (n.shifted(turns(1)), None)));
	polygon.extend(walk(upper, turns(-1), last.shifted(turns(1))));
	polygon.extend(cut[1..].iter().rev().map(|n| (*n, None)));
	Ok(polygon)
}

/// The nodes of a loop from `start` once around, without the closing node.
fn walk(l: &Loop, winding: [i32; 2], start: Node) -> Loop {
	let same = |n: &Node| (n.id, n.base.map(f64::to_bits)) == (start.id, start.base.map(f64::to_bits));
	let first = l.iter().position(|(n, _)| same(n)).unwrap_or(0);
	let offset = [0, 1].map(|i| start.turn[i] - l[first].0.turn[i]);
	(0..l.len())
		.map(|i| {
			let index = first + i;
			let (node, edge) = l[index % l.len()];
			let node = node.shifted(offset);
			(if index < l.len() { node } else { node.shifted(winding) }, edge)
		})
		.collect()
}
