//! Steady face expressions from noisy per-frame readings (near view only).
//!
//! The expression model gives eight scores every frame (neutral, happiness, surprise, sadness,
//! anger, disgust, fear, contempt) and they jump around. This turns them into events that mean something:
//!
//! * The scores are smoothed over a few frames.
//! * An expression must be the strongest, above `enter_score`, for `dwell_s` seconds before it
//!   is reported.
//! * Once an expression is reported, another one must beat it by `margin` before it replaces
//!   it, so the answer does not flicker between two similar faces.
//! * Only a change is reported: a held smile is announced once, not every frame.
//! * If no readings arrive for `max_gap_s` seconds (the person turned away or left), the state
//!   is forgotten, so the next face is announced again.

use neurosight_common::{Expression, ExpressionReading, EXPRESSION_COUNT};

#[derive(Clone, Debug)]
pub struct FaceConfig {
    /// Weight of the newest reading in the smoothing (0 to 1; larger = faster, noisier).
    pub alpha: f32,
    /// The best smoothed score must be at least this. With eight classes sharing the
    /// probability, a clear face rarely reaches the 0.5 that was used for three, so this is
    /// 0.40. Raise it if expressions fire on faces that are only slightly changed.
    pub enter_score: f32,
    /// A new expression must beat the reported one by this much.
    pub margin: f32,
    /// A new expression must hold this long before it is reported.
    pub dwell_s: f64,
    /// Forget everything after this long without a reading.
    pub max_gap_s: f64,
}

impl Default for FaceConfig {
    fn default() -> Self {
        Self {
            alpha: 0.35,
            enter_score: 0.40,
            margin: 0.15,
            dwell_s: 0.6,
            max_gap_s: 1.0,
        }
    }
}

pub struct ExpressionAnalyzer {
    cfg: FaceConfig,
    smooth: [f32; EXPRESSION_COUNT],
    seeded: bool,
    stable: Option<Expression>,
    candidate: Option<(Expression, f64)>,
    last_reading_t: f64,
}

impl ExpressionAnalyzer {
    pub fn new(cfg: FaceConfig) -> Self {
        Self {
            cfg,
            smooth: [0.0; EXPRESSION_COUNT],
            seeded: false,
            stable: None,
            candidate: None,
            last_reading_t: f64::NEG_INFINITY,
        }
    }

    /// The expression currently reported, if any.
    pub fn current(&self) -> Option<Expression> {
        self.stable
    }

    /// Forget everything (person left, or the view is not near).
    pub fn reset(&mut self) {
        *self = Self::new(self.cfg.clone());
    }

    /// Feed one frame's reading (`None` if there was no face to read). Returns the new
    /// expression and its smoothed score when the reported expression changes.
    pub fn process(
        &mut self,
        reading: Option<&ExpressionReading>,
        t: f64,
    ) -> Option<(Expression, f32)> {
        let r = match reading {
            Some(r) => r,
            None => {
                if t - self.last_reading_t > self.cfg.max_gap_s {
                    self.reset();
                }
                return None;
            }
        };
        self.last_reading_t = t;

        let scores = r.scores;
        if self.seeded {
            for i in 0..EXPRESSION_COUNT {
                self.smooth[i] = self.cfg.alpha * scores[i] + (1.0 - self.cfg.alpha) * self.smooth[i];
            }
        } else {
            self.smooth = scores;
            self.seeded = true;
        }

        // The strongest expression.
        let mut best = 0;
        for i in 1..EXPRESSION_COUNT {
            if self.smooth[i] > self.smooth[best] {
                best = i;
            }
        }
        let best_expr = Expression::ALL[best];
        let best_score = self.smooth[best];

        // What we want to report right now (None = nothing clear).
        let wanted = if best_score < self.cfg.enter_score {
            None
        } else {
            match self.stable {
                Some(s) if s != best_expr && best_score < self.smooth[s.index()] + self.cfg.margin => {
                    Some(s)
                }
                _ => Some(best_expr),
            }
        };

        match wanted {
            None => {
                self.candidate = None;
                None
            }
            Some(w) if Some(w) == self.stable => {
                self.candidate = None;
                None
            }
            Some(w) => match self.candidate {
                Some((c, since)) if c == w => {
                    if t - since >= self.cfg.dwell_s {
                        self.stable = Some(w);
                        self.candidate = None;
                        Some((w, self.smooth[w.index()].clamp(0.0, 1.0)))
                    } else {
                        None
                    }
                }
                _ => {
                    self.candidate = Some((w, t));
                    None
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = 1.0 / 30.0;

    fn smile() -> ExpressionReading {
        ExpressionReading::peak(Expression::Happiness, 0.9)
    }
    fn frown() -> ExpressionReading {
        ExpressionReading::peak(Expression::Sadness, 0.9)
    }
    fn neutral() -> ExpressionReading {
        ExpressionReading::peak(Expression::Neutral, 0.9)
    }
    fn unclear() -> ExpressionReading {
        // every class at 1/8: no expression is clearly the strongest
        ExpressionReading { scores: [0.125; EXPRESSION_COUNT] }
    }

    /// Feed `frames` copies of a reading starting at frame `start`; collect what is reported.
    fn feed(a: &mut ExpressionAnalyzer, r: &ExpressionReading, start: usize, frames: usize) -> Vec<Expression> {
        let mut out = Vec::new();
        for i in start..start + frames {
            if let Some((e, _)) = a.process(Some(r), i as f64 * DT) {
                out.push(e);
            }
        }
        out
    }

    #[test]
    fn a_held_smile_is_reported_once_after_the_dwell_time() {
        let mut a = ExpressionAnalyzer::new(FaceConfig::default());
        // Not yet reported after 0.3 s...
        assert!(feed(&mut a, &smile(), 0, 9).is_empty());
        // ...reported once by 1 s, and not again however long it is held.
        let got = feed(&mut a, &smile(), 9, 120);
        assert_eq!(got, vec![Expression::Happiness]);
    }

    #[test]
    fn changes_are_reported_in_order() {
        let mut a = ExpressionAnalyzer::new(FaceConfig::default());
        let mut all = feed(&mut a, &neutral(), 0, 40);
        all.extend(feed(&mut a, &smile(), 40, 60));
        all.extend(feed(&mut a, &frown(), 100, 60));
        all.extend(feed(&mut a, &neutral(), 160, 60));
        assert_eq!(
            all,
            vec![
                Expression::Neutral,
                Expression::Happiness,
                Expression::Sadness,
                Expression::Neutral
            ]
        );
    }

    #[test]
    fn a_one_frame_glitch_is_ignored() {
        let mut a = ExpressionAnalyzer::new(FaceConfig::default());
        let mut all = feed(&mut a, &neutral(), 0, 40);
        all.extend(feed(&mut a, &smile(), 40, 2)); // a 70 ms flash of a smile
        all.extend(feed(&mut a, &neutral(), 42, 40));
        assert_eq!(all, vec![Expression::Neutral]);
    }

    #[test]
    fn an_unclear_face_reports_nothing() {
        let mut a = ExpressionAnalyzer::new(FaceConfig::default());
        assert!(feed(&mut a, &unclear(), 0, 90).is_empty());
        assert_eq!(a.current(), None);
    }

    #[test]
    fn a_gap_in_readings_forgets_the_old_face() {
        let mut a = ExpressionAnalyzer::new(FaceConfig::default());
        assert_eq!(feed(&mut a, &smile(), 0, 40), vec![Expression::Happiness]);
        // 2 s without a face, then the same smile again: announced again.
        for i in 40..100 {
            assert!(a.process(None, i as f64 * DT).is_none());
        }
        assert_eq!(a.current(), None);
        assert_eq!(feed(&mut a, &smile(), 100, 40), vec![Expression::Happiness]);
    }

    #[test]
    fn a_short_gap_keeps_the_state() {
        let mut a = ExpressionAnalyzer::new(FaceConfig::default());
        assert_eq!(feed(&mut a, &smile(), 0, 40), vec![Expression::Happiness]);
        for i in 40..50 {
            a.process(None, i as f64 * DT); // 0.33 s: shorter than max_gap_s
        }
        assert_eq!(feed(&mut a, &smile(), 50, 40), Vec::<Expression>::new());
        assert_eq!(a.current(), Some(Expression::Happiness));
    }

    #[test]
    fn every_expression_is_reported_when_held() {
        for e in Expression::ALL {
            let mut a = ExpressionAnalyzer::new(FaceConfig::default());
            let r = ExpressionReading::peak(e, 0.8);
            assert_eq!(feed(&mut a, &r, 0, 60), vec![e], "{:?}", e);
        }
    }

    #[test]
    fn a_split_face_between_two_emotions_reports_the_clear_winner_only() {
        // fear 0.45 against surprise 0.40 is still reported (above enter_score), but only as one.
        let mut a = ExpressionAnalyzer::new(FaceConfig::default());
        let mut scores = [0.0125; EXPRESSION_COUNT];
        scores[Expression::Fear.index()] = 0.45;
        scores[Expression::Surprise.index()] = 0.40;
        let r = ExpressionReading { scores };
        assert_eq!(feed(&mut a, &r, 0, 60), vec![Expression::Fear]);
    }

    #[test]
    fn a_weak_best_score_reports_nothing() {
        let mut a = ExpressionAnalyzer::new(FaceConfig::default());
        let mut scores = [0.1; EXPRESSION_COUNT];
        scores[Expression::Contempt.index()] = 0.3; // below enter_score 0.40
        let r = ExpressionReading { scores };
        assert!(feed(&mut a, &r, 0, 90).is_empty());
    }
}
