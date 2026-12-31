pub(super) fn mismatch_reason(hits: impl IntoIterator<Item = (bool, bool)>) -> &'static str {
    let mut class_hit = false;
    let mut title_hit = false;
    for (class, title) in hits {
        class_hit |= class;
        title_hit |= title;
    }

    match (class_hit, title_hit) {
        (false, false) => "noWindowCandidates",
        (false, true) => "windowClassMismatch",
        (true, false) => "windowTitleMismatch",
        (true, true) => "windowFiltersMismatch",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_window_mismatch_reasons() {
        assert_eq!(mismatch_reason([]), "noWindowCandidates");
        assert_eq!(mismatch_reason([(false, false)]), "noWindowCandidates");
        assert_eq!(mismatch_reason([(false, true)]), "windowClassMismatch");
        assert_eq!(mismatch_reason([(true, false)]), "windowTitleMismatch");
        assert_eq!(
            mismatch_reason([(false, true), (true, false)]),
            "windowFiltersMismatch"
        );
    }
}
