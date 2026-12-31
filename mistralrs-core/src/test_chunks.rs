const FIXED: &[usize] = &[1, 2, 3, 5, 7, 11, 23, 1000];
const VARIABLE: &[&[usize]] = &[&[1, 7, 2, 11, 3], &[23, 2, 5, 1, 3, 1, 7]];

pub(crate) fn for_each_chunking<T>(
    input: &[T],
    is_boundary: impl Fn(usize) -> bool,
    mut check: impl FnMut(&[&[T]], &str),
) {
    check(&[input], "whole");
    let boundaries: Vec<_> = (0..=input.len()).filter(|&i| is_boundary(i)).collect();
    for &split in &boundaries {
        check(
            &[&input[..split], &input[split..]],
            &format!("split at {split}"),
        );
    }
    for sizes in FIXED
        .iter()
        .map(std::slice::from_ref)
        .chain(VARIABLE.iter().copied())
    {
        let mut chunks = Vec::new();
        let mut start = 0;
        for size in sizes.iter().cycle() {
            let end = (start + size).min(boundaries.len() - 1);
            chunks.push(&input[boundaries[start]..boundaries[end]]);
            if end == boundaries.len() - 1 {
                break;
            }
            start = end;
        }
        check(&chunks, &format!("sizes {sizes:?}"));
    }
}
