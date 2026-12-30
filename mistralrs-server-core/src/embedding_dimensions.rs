const MIN_MATRYOSHKA_DIMENSIONS: usize = 32;

pub(super) fn valid_dimensions(requested: usize, maximum: usize) -> bool {
    (MIN_MATRYOSHKA_DIMENSIONS..=maximum).contains(&requested)
}

pub(super) fn resize_embedding(
    mut vector: Vec<f32>,
    dimensions: Option<(usize, usize)>,
) -> Result<Vec<f32>, &'static str> {
    let Some((requested, maximum)) = dimensions else {
        return Ok(vector);
    };
    if vector.len() != maximum || !valid_dimensions(requested, maximum) {
        return Err("Unexpected embedding width for Matryoshka model");
    }
    if requested == maximum {
        return Ok(vector);
    }
    vector.truncate(requested);
    let norm = vector
        .iter()
        .map(|&value| f64::from(value).powi(2))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err("Cannot normalize truncated embedding");
    }
    for value in &mut vector {
        *value = (f64::from(*value) / norm) as f32;
    }
    Ok(vector)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_bounds_and_preserves_full_vector() {
        for invalid in [0, 31, 4097] {
            assert!(!valid_dimensions(invalid, 4096));
        }
        assert!(valid_dimensions(1024, 4096));
        let original = vec![0.5; 4096];
        assert_eq!(resize_embedding(original.clone(), None).unwrap(), original);
        assert_eq!(
            resize_embedding(original.clone(), Some((4096, 4096))).unwrap(),
            original
        );
    }

    #[test]
    fn truncates_prefix_and_normalizes() {
        let mut input = vec![0.0; 4096];
        input[0] = 3.0;
        input[1] = 4.0;
        input[1024] = 1000.0;
        let output = resize_embedding(input, Some((1024, 4096))).unwrap();
        assert_eq!(output.len(), 1024);
        assert!((output[0] - 0.6).abs() < 1e-6);
        assert!((output[1] - 0.8).abs() < 1e-6);
        assert!(output[2..].iter().all(|&value| value == 0.0));
        assert!((output.iter().map(|&x| x * x).sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_mismatched_width_and_degenerate_norm() {
        assert!(resize_embedding(vec![1.0; 1024], Some((1024, 4096))).is_err());
        assert!(resize_embedding(vec![0.0; 4096], Some((1024, 4096))).is_err());
        assert!(resize_embedding(vec![f32::NAN; 4096], Some((1024, 4096))).is_err());
    }
}
