//! Game-owned input policy for the streaming free-drive desktop window.
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;

use manifoldx_sdk::{FrameInput, FrameOutput, FRAME_POLICY_NAME};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};

const BUTTONS: [&str; 10] = [
    "ArrowLeft",
    "a",
    "ArrowRight",
    "d",
    "ArrowUp",
    "w",
    "ArrowDown",
    "s",
    "Space",
    "Escape",
];
const LEFT: u64 = 0b11;
const RIGHT: u64 = 0b11 << 2;
const THROTTLE: u64 = 0b11 << 4;
const BRAKE: u64 = 0b11 << 6;
const HANDBRAKE: u64 = 1 << 8;
const PAUSE: u64 = 1 << 9;
const STEER_RISE: f64 = 0.30;
const STEER_RETURN: f64 = 0.18;
const PEDAL_RISE: f64 = 0.20;

struct Driver {
    steer: f64,
    throttle: f64,
    brake: f64,
    driving: bool,
}

impl Driver {
    fn new(driving: bool) -> Self {
        Self {
            steer: 0.0,
            throttle: 0.0,
            brake: 0.0,
            driving,
        }
    }

    fn step(&mut self, input: &FrameInput) -> FrameOutput {
        if input.pressed & PAUSE != 0 {
            *self = Self::new(!self.driving);
        }
        if !self.driving {
            return FrameOutput::default();
        }
        let dt = input.dt.clamp(0.0, 0.05);
        let held = |mask| f64::from(u8::from(input.held & mask != 0));
        let target = held(RIGHT) - held(LEFT);
        let (target, seconds) = if target == 0.0 || self.steer * target < 0.0 {
            (0.0, STEER_RETURN)
        } else {
            (target, STEER_RISE)
        };
        let change = dt / seconds;
        self.steer += (target - self.steer).clamp(-change, change);
        let pedal = |value: f64, mask| {
            if held(mask) != 0.0 {
                (value + dt / PEDAL_RISE).min(1.0)
            } else {
                0.0
            }
        };
        self.throttle = pedal(self.throttle, THROTTLE);
        self.brake = pedal(self.brake, BRAKE);
        FrameOutput {
            drive: 1,
            controls: [self.steer, self.throttle, self.brake, held(HANDBRAKE)],
            ..FrameOutput::default()
        }
    }
}

struct Policy {
    driver: Driver,
    // Driving page, pause page, pause button, resume button.
    pages: Option<(u32, u32, u64, u64)>,
}

impl Policy {
    fn step(&mut self, input: &FrameInput) -> FrameOutput {
        let mut input = *input;
        if let Some((_, _, pause, resume)) = self.pages {
            let action = if self.driver.driving { pause } else { resume };
            if input.gui_click_present != 0 && input.gui_click == action {
                input.pressed |= PAUSE;
            }
        }
        let mut output = self.driver.step(&input);
        if let Some((drive, pause, _, _)) = self.pages {
            output.set_gui_page = 1;
            output.gui_page = if self.driver.driving { drive } else { pause };
        }
        output
    }
}

unsafe extern "C" fn reduce(
    context: *mut c_void,
    input: *const FrameInput,
    output: *mut FrameOutput,
) -> i32 {
    // The engine holds the capsule and passes live frame values. Fail promptly
    // if a caller tries to use one policy concurrently in multiple windows.
    let (Some(state), Some(input), Some(output)) = (
        unsafe { context.cast::<Mutex<Policy>>().as_ref() },
        unsafe { input.as_ref() },
        unsafe { output.as_mut() },
    ) else {
        return 1;
    };
    let Ok(mut state) = state.try_lock() else {
        return 2;
    };
    *output = state.step(input);
    0
}

unsafe extern "C" fn release(capsule: *mut pyo3::ffi::PyObject) {
    let context = unsafe { pyo3::ffi::PyCapsule_GetContext(capsule) };
    if !context.is_null() {
        drop(unsafe { Box::from_raw(context.cast::<Mutex<Policy>>()) });
    }
}

#[pyfunction]
#[pyo3(signature = (driving=true, pages=None))]
fn frame_policy(
    py: Python<'_>,
    driving: bool,
    pages: Option<(u32, u32, u64, u64)>,
) -> PyResult<(Bound<'_, PyCapsule>, [&'static str; 10])> {
    let pointer = NonNull::new(reduce as *mut c_void).unwrap();
    let capsule = unsafe {
        PyCapsule::new_with_pointer_and_destructor(py, pointer, FRAME_POLICY_NAME, Some(release))?
    };
    let state = Box::into_raw(Box::new(Mutex::new(Policy {
        driver: Driver::new(driving),
        pages,
    })));
    if let Err(error) = capsule.set_context(state.cast()) {
        drop(unsafe { Box::from_raw(state) });
        return Err(error);
    }
    Ok((capsule, BUTTONS))
}

#[pymodule(gil_used = false)]
fn _contravia_frame(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(frame_policy, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_and_resume_select_the_game_pages_on_click() {
        let mut policy = Policy {
            driver: Driver::new(true),
            pages: Some((1, 2, 10, 20)),
        };
        let mut input = FrameInput {
            gui_click_present: 1,
            gui_click: 10,
            ..FrameInput::default()
        };
        let paused = policy.step(&input);
        assert_eq!(
            (paused.drive, paused.set_gui_page, paused.gui_page),
            (0, 1, 2)
        );
        input.gui_click = 20;
        let resumed = policy.step(&input);
        assert_eq!(
            (resumed.drive, resumed.set_gui_page, resumed.gui_page),
            (1, 1, 1)
        );
    }

    #[test]
    fn keeps_the_input_rates_and_clears_the_pedals_between_modes() {
        let mut driver = Driver::new(true);
        let mut input = FrameInput {
            held: RIGHT | THROTTLE,
            dt: 0.05,
            ..FrameInput::default()
        };
        let first = driver.step(&input);
        assert_eq!(first.controls, [0.05 / STEER_RISE, 0.25, 0.0, 0.0]);
        input.held = LEFT | BRAKE | HANDBRAKE;
        assert_eq!(driver.step(&input).controls, [0.0, 0.0, 0.25, 1.0]);
        assert!(driver.step(&input).controls[0] < 0.0);
        input.pressed = PAUSE;
        assert_eq!(driver.step(&input).drive, 0);
        input.held = 0;
        assert_eq!(driver.step(&input).controls, [0.0; 4]);
    }
}
