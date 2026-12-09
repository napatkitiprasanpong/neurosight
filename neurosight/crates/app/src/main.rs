//! NeuroSight: watch the webcam, work out what is happening, respond.
//!
//! The program is three parts in a row:
//!
//!   1. Collection (`neurosight-collection`): camera, body pose, face expression, and the
//!      near / far view switch. Produces an `Observation` for every frame.
//!   2. Analysis (`neurosight-analysis`): turns observations into events (waving, nodding,
//!      shaking, smile, frown, neutral, where a person is and how far).
//!   3. Response (`neurosight-response`): turns events into stimulation patterns and plays them
//!      on a SIMULATED receiver (later: the FPGA vibration grid). Nothing is sent to any device.
//!
//! Usage:
//!   neurosight [--camera N] [--camera-off] [--model PATH] [--expression-model PATH]
//!              [--motion] [--view auto|near|far] [--no-stim] [--log FILE] [--no-window]
//!              [--mirror] [--debug] [--sim HOST:PORT]
//!
//!   --camera N               camera number (default 0)
//!   --camera-off             start with the camera turned off (turn it on in the window)
//!   --model PATH             MoveNet ONNX model (default: look in the models folder)
//!   --expression-model PATH  FER+ ONNX model for smile / frown / neutral (default: look in models)
//!   --motion                 start in motion-only mode instead of pose mode
//!   --view auto|near|far     auto (default) switches by distance; near / far lock the view
//!   --no-stim                start with the simulated stimulation turned off
//!   --log FILE               append every stimulation pattern to FILE as one line of JSON
//!   --no-window              console only: no window and no buttons
//!   --mirror                 flip the camera picture like a mirror (the text still uses the
//!                            camera's own left and right)
//!   --debug                  print numbers twice a second, for tuning thresholds
//!   --sim HOST:PORT          send angle, distance and gesture to the FreeCAD simulator
//!                            (one JSON line per camera frame over UDP), e.g. 127.0.0.1:5005
//!
//! Keys: C camera, P pose, M motion, S stim, R mirror, V view (auto / near / far), Esc quit.
//!
//! Near view (a person closer than about 1.5 m): appeared / left, waving, nodding, shaking the
//! head, looking around, handshake offer, smile / frown / neutral.
//! Far view: only people who look at the user count; reports appeared / left, waving, and where
//! the person is (angle) and how far away.
//! Motion-only mode (no model) can only report still / moving / waving.

use std::process;
use std::time::{Duration, Instant};

use neurosight_analysis::{Analyzer, AnalyzerConfig};
use neurosight_collection::{Captured, Collector, ViewConfig, WebcamSource, LIGHTNING_INPUT_SIZE};
use neurosight_common::{bearing_phrase, Event, Expression, Pose, Subject, ViewMode};
use neurosight_response::stim::Stimulation;

mod bridge;
mod preview;
mod ui;
use bridge::Bridge;
use preview::{Flash, Overlay, Preview};
use ui::{ModeChoice, UiAction, UiState, ViewChoice};

const GRAY_W: usize = 80;
const GRAY_H: usize = 60;
/// Width of the picture shown in the window.
const PREVIEW_W: usize = 640;
const USAGE: &str = "Usage: neurosight [--camera N] [--camera-off] [--model PATH] [--expression-model PATH] [--motion] [--view auto|near|far] [--no-stim] [--log FILE] [--no-window] [--mirror] [--debug] [--sim HOST:PORT]";

struct Args {
    camera: u32,
    camera_off: bool,
    model: Option<String>,
    expression_model: Option<String>,
    motion_only: bool,
    view: ViewChoice,
    stim: bool,
    log: Option<String>,
    window: bool,
    mirror: bool,
    debug: bool,
    sim: Option<String>,
}

fn parse_args() -> Args {
    let mut args = Args {
        camera: 0,
        camera_off: false,
        model: None,
        expression_model: None,
        motion_only: false,
        view: ViewChoice::Auto,
        stim: true,
        log: None,
        window: true,
        mirror: false,
        debug: false,
        sim: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--camera" => {
                let value = it.next().unwrap_or_default();
                args.camera = value.parse().unwrap_or_else(|_| {
                    eprintln!("--camera needs a number, got '{}'", value);
                    process::exit(2);
                });
            }
            "--camera-off" => args.camera_off = true,
            "--model" => {
                args.model = Some(it.next().unwrap_or_else(|| {
                    eprintln!("--model needs a file path");
                    process::exit(2);
                }));
            }
            "--expression-model" => {
                args.expression_model = Some(it.next().unwrap_or_else(|| {
                    eprintln!("--expression-model needs a file path");
                    process::exit(2);
                }));
            }
            "--motion" => args.motion_only = true,
            "--view" => {
                let value = it.next().unwrap_or_default();
                args.view = match value.as_str() {
                    "auto" => ViewChoice::Auto,
                    "near" => ViewChoice::Near,
                    "far" => ViewChoice::Far,
                    other => {
                        eprintln!("--view needs auto, near or far, got '{}'", other);
                        process::exit(2);
                    }
                };
            }
            "--no-stim" => args.stim = false,
            "--log" => {
                args.log = Some(it.next().unwrap_or_else(|| {
                    eprintln!("--log needs a file path");
                    process::exit(2);
                }));
            }
            "--no-window" => args.window = false,
            "--mirror" => args.mirror = true,
            "--debug" => args.debug = true,
            "--sim" => {
                args.sim = Some(it.next().unwrap_or_else(|| {
                    eprintln!("--sim needs HOST:PORT, for example 127.0.0.1:5005");
                    process::exit(2);
                }));
            }
            "-h" | "--help" => {
                println!("{}", USAGE);
                process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                eprintln!("{}", USAGE);
                process::exit(2);
            }
        }
    }
    args
}

// ------------------------------------------------------------------ engine

fn expression_name(e: Expression) -> &'static str {
    match e {
        Expression::Smile => "smile",
        Expression::Frown => "frown",
        Expression::Neutral => "neutral",
    }
}

/// Part 1 (Collection) and Part 2 (Analysis) behind the mode buttons. The models are loaded the
/// first time they are needed and then kept, so switching modes back and forth is quick.
struct Engine {
    collector: Collector,
    analyzer: Analyzer,
    use_pose: bool,
    model_arg: Option<String>,
    expression_arg: Option<String>,
    last_view: ViewMode,
    last_subject: Option<Subject>,
}

impl Engine {
    fn new(model_arg: Option<String>, expression_arg: Option<String>) -> Self {
        Self {
            collector: Collector::new(ViewConfig::default()),
            analyzer: Analyzer::new(AnalyzerConfig::default()),
            use_pose: false,
            model_arg,
            expression_arg,
            last_view: ViewMode::Far,
            last_subject: None,
        }
    }

    fn load_pose(&mut self) -> Result<String, String> {
        self.collector.load_pose(&self.model_arg)
    }

    /// Try to load the optional face-expression model.
    fn load_expression(&mut self) -> Result<String, String> {
        self.collector.load_expression(&self.expression_arg)
    }

    fn set_mode(&mut self, mode: ModeChoice) -> Result<(), String> {
        match mode {
            ModeChoice::Motion => {
                self.use_pose = false;
            }
            ModeChoice::Pose => {
                self.load_pose()?;
                self.use_pose = true;
            }
        }
        self.reset();
        Ok(())
    }

    fn mode(&self) -> ModeChoice {
        if self.use_pose {
            ModeChoice::Pose
        } else {
            ModeChoice::Motion
        }
    }

    /// Forget what was seen so far (after a mode change or when the camera comes back).
    fn reset(&mut self) {
        self.collector.reset();
        self.analyzer.reset();
        self.last_subject = None;
    }

    /// Collect and analyze one camera frame.
    fn analyse(
        &mut self,
        captured: &Captured,
        t: f64,
        last_pose: &mut Option<Pose>,
    ) -> Result<Vec<Event>, String> {
        let obs = self.collector.collect(captured, t, self.use_pose)?;
        self.last_view = obs.view;
        self.last_subject = obs.subject;
        *last_pose = obs.pose.clone();
        Ok(self.analyzer.process(&obs))
    }

    /// One line for the top of the camera picture.
    fn status_line(&self) -> String {
        if self.use_pose && self.collector.has_pose() {
            let lock = if self.collector.forced_view().is_some() { " (locked)" } else { "" };
            let view = format!("{} VIEW{}", self.last_view.as_str().to_uppercase(), lock);
            match &self.last_subject {
                Some(s) => {
                    let looking = if s.facing { "looking at you" } else { "not looking at you" };
                    let face = match (self.last_view, self.analyzer.expression()) {
                        (ViewMode::Near, Some(e)) => format!("  face: {}", expression_name(e)),
                        _ => String::new(),
                    };
                    format!(
                        "POSE  {}  {:.1} m, {}, {}{}",
                        view,
                        s.distance_m,
                        bearing_phrase(s.bearing_deg),
                        looking,
                        face
                    )
                }
                None => format!("POSE  {}  no person seen", view),
            }
        } else {
            format!(
                "MOTION-ONLY MODE   state: {}   motion: {:.1}%",
                self.analyzer.motion_state(),
                self.analyzer.motion_stats().motion_ratio * 100.0
            )
        }
    }

    /// Numbers for tuning (printed with --debug).
    fn debug_line(&self) -> String {
        if self.use_pose && self.collector.has_pose() {
            let d = self.analyzer.pose_debug();
            let place = match &self.last_subject {
                Some(s) => format!(
                    "distance={:.2}m bearing={:+.1}deg facing={}",
                    s.distance_m, s.bearing_deg, s.facing
                ),
                None => "no subject".to_string(),
            };
            format!(
                "    debug: view={} {} person={} shoulder_width={:.2} hands_raised(L/R)={}/{} wave_changes(L/R)={}/{} head_offset(x/y)={:+.2}/{:+.2} shake_changes={} nod_changes={}",
                self.last_view.as_str(),
                place,
                d.person_visible,
                d.shoulder_span,
                d.left_raised,
                d.right_raised,
                d.left_reversals,
                d.right_reversals,
                d.head_dx,
                d.head_dy,
                d.shake_reversals,
                d.nod_reversals
            )
        } else {
            let s = self.analyzer.motion_stats();
            let cx = match s.centroid_x {
                Some(x) => format!("{:.2}", x),
                None => "--".to_string(),
            };
            format!(
                "    debug: state={} motion={:.1}% center_x={} direction_changes={}",
                self.analyzer.motion_state(),
                s.motion_ratio * 100.0,
                cx,
                s.reversals
            )
        }
    }
}

// ------------------------------------------------------------------ camera

fn open_camera(index: u32) -> Result<WebcamSource, String> {
    WebcamSource::open(index, GRAY_W, GRAY_H, LIGHTNING_INPUT_SIZE, PREVIEW_W).map_err(|e| {
        format!(
            "Could not open camera {}: {}. Check that a webcam is connected and that this program is allowed to use it.",
            index, e
        )
    })
}

// -------------------------------------------------------------------- main

fn main() {
    let args = parse_args();

    // --- Part 1 + 2: collection and analysis
    let mut engine = Engine::new(args.model.clone(), args.expression_model.clone());
    engine.collector.force_view(args.view.forced());
    let mut ui_state = UiState {
        camera_on: false,
        mode: ModeChoice::Motion,
        stim: args.stim,
        mirror: args.mirror,
        view: args.view,
        message: String::new(),
    };
    if args.motion_only {
        println!("MOTION-ONLY MODE: you used --motion");
    } else {
        match engine.load_pose() {
            Ok(description) => {
                engine.use_pose = true;
                ui_state.mode = ModeChoice::Pose;
                println!("POSE MODE: model {}", description);
                match engine.load_expression() {
                    Ok(path) => println!("FACE MODEL: {} (smile / frown / neutral in near view)", path),
                    Err(why) => {
                        println!("No face model, so no smile / frown / neutral: {}", why);
                        println!("(Everything else works. See models/README.md to add it.)");
                    }
                }
            }
            Err(why) => {
                eprintln!();
                eprintln!("*** MOTION-ONLY MODE: {}", why);
                eprintln!("*** In this mode only still / moving / waving can be recognized.");
                eprintln!("*** Near / far view, head gestures, expressions, angle and distance");
                eprintln!("*** need the pose model: see models/README.md.");
                eprintln!();
                ui_state.message = format!("Motion-only mode: {}", why);
            }
        }
    }

    // --- window
    let mut preview: Option<Preview> = if args.window {
        match Preview::open() {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("Could not open the window: {} (continuing in the console only)", e);
                None
            }
        }
    } else {
        None
    };

    // --- camera
    let mut camera: Option<WebcamSource> = None;
    if args.camera_off {
        if preview.is_none() {
            eprintln!("--camera-off needs the window (there is no way to turn the camera on).");
            process::exit(2);
        }
    } else {
        match open_camera(args.camera) {
            Ok(c) => {
                camera = Some(c);
                ui_state.camera_on = true;
            }
            Err(e) => {
                eprintln!("{}", e);
                if preview.is_none() {
                    process::exit(1);
                }
                ui_state.message = e;
            }
        }
    }

    // --- Part 3: response (simulated stimulation)
    let mut stimulation: Option<Stimulation> = if args.stim {
        Some(Stimulation::new(args.log.as_deref()))
    } else {
        None
    };

    // --- Link to the FreeCAD simulator (only when --sim is given)
    let mut bridge: Option<Bridge> = match args.sim.as_deref() {
        Some(addr) => match Bridge::new(addr) {
            Ok(b) => {
                println!("Sending to the FreeCAD simulator at {}.", addr);
                if !engine.use_pose {
                    println!("Note: motion-only mode has no angle or distance, so the simulator will stay idle until pose mode is on (press P).");
                }
                Some(b)
            }
            Err(e) => {
                eprintln!("{}", e);
                None
            }
        },
        None => None,
    };

    println!(
        "NeuroSight is running in {}. Press Ctrl+C{} to stop.",
        engine.mode().name(),
        if preview.is_some() { " or Esc in the window" } else { "" }
    );

    let mut last_pose: Option<Pose> = None;
    let mut last_event_text = String::new();
    let mut last_flash: Option<Flash> = None;
    let mut printed_view = ViewMode::Far;
    let start = Instant::now();
    let mut last_debug = 0.0_f64;

    loop {
        // 1. The next camera picture (or a short pause while the camera is off).
        let mut captured: Option<Captured> = None;
        if let Some(cam) = camera.as_mut() {
            match cam.next_frame() {
                Ok(f) => captured = Some(f),
                Err(e) => {
                    let message = format!("Lost the camera: {}", e);
                    eprintln!("{}", message);
                    if preview.is_none() {
                        process::exit(1);
                    }
                    camera = None;
                    ui_state.camera_on = false;
                    ui_state.message = message;
                    last_pose = None;
                }
            }
        } else {
            std::thread::sleep(Duration::from_millis(33));
        }
        let t = start.elapsed().as_secs_f64();

        // 2. Collection + Analysis.
        if let Some(c) = captured.as_ref() {
            match engine.analyse(c, t, &mut last_pose) {
                Ok(events) => {
                    if engine.use_pose && engine.last_view != printed_view {
                        printed_view = engine.last_view;
                        println!(
                            "[{:7.2}s] View: {} ({}).",
                            t,
                            printed_view.as_str().to_uppercase(),
                            match printed_view {
                                ViewMode::Near => "head gestures and face expressions are checked",
                                ViewMode::Far => "only people looking at you; angle and distance",
                            }
                        );
                    }
                    if let Some(problem) = engine.collector.take_expression_problem() {
                        eprintln!("{}", problem);
                        ui_state.message = problem;
                    }
                    for event in events {
                        println!("[{:7.2}s] {}", t, event.to_text());
                        last_event_text = format!("[{:.1}s] {}", t, event.to_text());
                        // 3. Response.
                        if let Some(stimulation) = stimulation.as_mut() {
                            stimulation.on_event(&event, t);
                        }
                        // Link to the FreeCAD simulator (nods and shakes are held a moment).
                        if let Some(b) = bridge.as_mut() {
                            b.on_event(event.action, t);
                        }
                    }
                    if let Some(b) = bridge.as_mut() {
                        // Pose mode only: motion-only mode has no subject, so "not seen" is sent.
                        let subject = if engine.use_pose { engine.last_subject.as_ref() } else { None };
                        b.send(t, subject, engine.last_view, engine.analyzer.expression());
                    }
                }
                Err(e) => {
                    // The pose model failed on a frame: fall back to motion-only mode.
                    let message = format!("Pose model problem: {}. Switched to motion-only mode.", e);
                    eprintln!("{}", message);
                    let _ = engine.set_mode(ModeChoice::Motion);
                    ui_state.mode = ModeChoice::Motion;
                    ui_state.message = message;
                    last_pose = None;
                }
            }
            if args.debug && t - last_debug >= 0.5 {
                last_debug = t;
                println!("{}", engine.debug_line());
            }
        }

        // 3. Response: simulated stimulation (keeps playing even while the camera is off).
        if let Some(stimulation) = stimulation.as_mut() {
            if let Some(flash) = stimulation.tick(t) {
                last_flash = Some(Flash {
                    col: flash.col,
                    row: flash.row,
                    brightness: flash.brightness,
                    at_s: t,
                });
            }
        }

        // 4. Window: draw, then collect clicks and key presses.
        let mut actions: Vec<UiAction> = Vec::new();
        let mut stop = false;
        let mut drop_window = false;
        if let Some(p) = preview.as_mut() {
            let status = engine.status_line();
            let overlay = Overlay {
                status: &status,
                event_text: &last_event_text,
                pose: last_pose.as_ref(),
                flash: last_flash,
                now_s: t,
            };
            let frame = captured.as_ref().map(|c| &c.preview);
            match p.draw(frame, &overlay, &ui_state) {
                Ok(()) => {
                    if !p.is_open() {
                        stop = true;
                    }
                    actions = p.poll_actions();
                }
                Err(e) => {
                    eprintln!("Window problem: {} (closing it)", e);
                    drop_window = true;
                }
            }
        }
        if drop_window {
            preview = None;
            if camera.is_none() {
                process::exit(1);
            }
        }
        if stop {
            println!("Window closed. Stopping.");
            break;
        }

        // 5. Apply what the user asked for.
        for action in actions {
            match action {
                UiAction::ToggleCamera => {
                    if camera.is_some() {
                        camera = None;
                        ui_state.camera_on = false;
                        ui_state.message = "Camera turned off.".to_string();
                        last_pose = None;
                        engine.reset();
                        println!("Camera turned off.");
                    } else {
                        match open_camera(args.camera) {
                            Ok(c) => {
                                camera = Some(c);
                                ui_state.camera_on = true;
                                ui_state.message = "Camera turned on.".to_string();
                                engine.reset();
                                println!("Camera turned on.");
                            }
                            Err(e) => {
                                eprintln!("{}", e);
                                ui_state.message = e;
                            }
                        }
                    }
                }
                UiAction::SetMode(mode) => match engine.set_mode(mode) {
                    Ok(()) => {
                        ui_state.mode = mode;
                        ui_state.message = format!("Now in {}.", mode.name());
                        last_pose = None;
                        println!("Now in {}.", mode.name());
                        if mode == ModeChoice::Pose && !engine.collector.has_expression() {
                            if let Err(why) = engine.load_expression() {
                                println!("No face model: {}", why);
                            }
                        }
                    }
                    Err(why) => {
                        let message = format!("Could not switch to {}: {}", mode.name(), why);
                        eprintln!("{}", message);
                        ui_state.mode = engine.mode();
                        ui_state.message = message;
                    }
                },
                UiAction::CycleView => {
                    ui_state.view = ui_state.view.next();
                    engine.collector.force_view(ui_state.view.forced());
                    ui_state.message = format!("View: {}.", ui_state.view.name());
                    println!("View: {}.", ui_state.view.name());
                }
                UiAction::ToggleStim => {
                    if stimulation.is_some() {
                        stimulation = None;
                        ui_state.stim = false;
                        ui_state.message = "Stimulation simulation turned off.".to_string();
                    } else {
                        stimulation = Some(Stimulation::new(args.log.as_deref()));
                        ui_state.stim = true;
                        ui_state.message = "Stimulation simulation turned on.".to_string();
                    }
                }
                UiAction::ToggleMirror => {
                    ui_state.mirror = !ui_state.mirror;
                    ui_state.message = if ui_state.mirror {
                        "Mirror on: the picture is flipped, but the text still uses the camera's left and right.".to_string()
                    } else {
                        "Mirror off.".to_string()
                    };
                }
            }
        }
    }
}
