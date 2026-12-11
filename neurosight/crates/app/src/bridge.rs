//! Sends what NeuroSight sees to the FreeCAD simulator: one JSON line per camera frame (UDP).
//! Local simulation link only. Nothing is sent to any device.
//!
//! Packet format (one UDP datagram per camera frame):
//!   {"t":12.340,"seen":true,"bearing":-12.5,"dist":1.80,"facing":true,"view":"far","gesture":"neutral"}
//!
//! `gesture` is one of: neutral, nod, shake, or a face expression: happiness, sadness, anger,
//! fear, surprise, disgust, contempt. A nod or shake that was just reported wins over the face.
//!   {"t":12.373,"seen":false,"view":"far","gesture":"neutral"}

use std::net::UdpSocket;

use neurosight_common::{Action, Expression, Subject, ViewMode};

/// How long a nod or a head shake stays "on" after it was reported (seconds).
const GESTURE_HOLD_S: f64 = 1.5;

pub struct Bridge {
    socket: UdpSocket,
    target: String,
    /// "nod" or "shake" while one is being held, with the time it ends.
    transient: Option<(&'static str, f64)>,
}

impl Bridge {
    pub fn new(target: &str) -> Result<Self, String> {
        let socket = UdpSocket::bind("127.0.0.1:0").map_err(|e| format!("bridge: {}", e))?;
        Ok(Self {
            socket,
            target: target.to_string(),
            transient: None,
        })
    }

    /// Call for every event the analyzer reports.
    pub fn on_event(&mut self, action: Action, t: f64) {
        match action {
            Action::Nodding => self.transient = Some(("nod", t + GESTURE_HOLD_S)),
            Action::ShakingHead => self.transient = Some(("shake", t + GESTURE_HOLD_S)),
            _ => {}
        }
    }

    /// Call once per analysed camera frame.
    pub fn send(
        &mut self,
        t: f64,
        subject: Option<&Subject>,
        view: ViewMode,
        face: Option<Expression>,
    ) {
        let line = self.make_line(t, subject, view, face);
        // UDP to localhost: if the simulator is not listening, the packet is simply lost.
        let _ = self.socket.send_to(line.as_bytes(), &self.target);
    }

    /// Build the JSON line for one frame (kept separate from `send` so it can be tested).
    fn make_line(
        &mut self,
        t: f64,
        subject: Option<&Subject>,
        view: ViewMode,
        face: Option<Expression>,
    ) -> String {
        if let Some((_, until)) = self.transient {
            if t > until {
                self.transient = None;
            }
        }
        let gesture = match self.transient {
            Some((g, _)) => g,
            None => match face {
                Some(e) => e.as_str(),
                None => "neutral",
            },
        };
        match subject {
            Some(s) if s.bearing_deg.is_finite() && s.distance_m.is_finite() => format!(
                "{{\"t\":{:.3},\"seen\":true,\"bearing\":{:.1},\"dist\":{:.2},\
                 \"facing\":{},\"view\":\"{}\",\"gesture\":\"{}\"}}",
                t,
                s.bearing_deg,
                s.distance_m,
                s.facing,
                view.as_str(),
                gesture
            ),
            _ => format!(
                "{{\"t\":{:.3},\"seen\":false,\"view\":\"{}\",\"gesture\":\"neutral\"}}",
                t,
                view.as_str()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn subject(bearing: f32, dist: f32) -> Subject {
        Subject {
            mid_x: 0.5,
            mid_y: 0.5,
            span: 0.2,
            facing: true,
            bearing_deg: bearing,
            distance_m: dist,
        }
    }

    #[test]
    fn seen_packet_has_all_fields() {
        let mut b = Bridge::new("127.0.0.1:5005").unwrap();
        let s = subject(-12.5, 1.8);
        let line = b.make_line(12.34, Some(&s), ViewMode::Far, None);
        assert_eq!(
            line,
            "{\"t\":12.340,\"seen\":true,\"bearing\":-12.5,\"dist\":1.80,\"facing\":true,\"view\":\"far\",\"gesture\":\"neutral\"}"
        );
    }

    #[test]
    fn nobody_seen_packet_is_idle() {
        let mut b = Bridge::new("127.0.0.1:5005").unwrap();
        let line = b.make_line(1.0, None, ViewMode::Near, Some(Expression::Happiness));
        assert!(line.contains("\"seen\":false"));
        assert!(line.contains("\"gesture\":\"neutral\""));
    }

    #[test]
    fn nod_is_held_then_released() {
        let mut b = Bridge::new("127.0.0.1:5005").unwrap();
        let s = subject(0.0, 0.8);
        b.on_event(Action::Nodding, 10.0);
        assert!(b.make_line(10.5, Some(&s), ViewMode::Near, None).contains("\"gesture\":\"nod\""));
        assert!(b.make_line(12.0, Some(&s), ViewMode::Near, None).contains("\"gesture\":\"neutral\""));
    }

    #[test]
    fn every_expression_is_sent_under_its_own_name() {
        let mut b = Bridge::new("127.0.0.1:5005").unwrap();
        let s = subject(0.0, 0.8);
        let want = [
            (Expression::Happiness, "happiness"),
            (Expression::Sadness, "sadness"),
            (Expression::Anger, "anger"),
            (Expression::Fear, "fear"),
            (Expression::Surprise, "surprise"),
            (Expression::Disgust, "disgust"),
            (Expression::Contempt, "contempt"),
            (Expression::Neutral, "neutral"),
        ];
        for (e, name) in want {
            let line = b.make_line(1.0, Some(&s), ViewMode::Near, Some(e));
            assert!(line.contains(&format!("\"gesture\":\"{}\"", name)), "{}", line);
        }
    }

    #[test]
    fn a_fresh_nod_wins_over_the_face() {
        let mut b = Bridge::new("127.0.0.1:5005").unwrap();
        let s = subject(0.0, 0.8);
        b.on_event(Action::Nodding, 5.0);
        let line = b.make_line(5.2, Some(&s), ViewMode::Near, Some(Expression::Anger));
        assert!(line.contains("\"gesture\":\"nod\""));
    }
}
