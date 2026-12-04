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

unsafe extern "C" fn reduce(
    context: *mut c_void,
    input: *const FrameInput,
    output: *mut FrameOutput,
) -> i32 {
    // The engine holds the capsule and passes live frame values. Fail promptly
    // if a caller tries to use one policy concurrently in multiple windows.
    let (Some(state), Some(input), Some(output)) = (
        unsafe { context.cast::<Mutex<Driver>>().as_ref() },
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
        drop(unsafe { Box::from_raw(context.cast::<Mutex<Driver>>()) });
    }
}

#[pyfunction]
#[pyo3(signature = (driving=true))]
fn frame_policy(
    py: Python<'_>,
    driving: bool,
) -> PyResult<(Bound<'_, PyCapsule>, [&'static str; 10])> {
    let pointer = NonNull::new(reduce as *mut c_void).unwrap();
    let capsule = unsafe {
        PyCapsule::new_with_pointer_and_destructor(py, pointer, FRAME_POLICY_NAME, Some(release))?
    };
    let state = Box::into_raw(Box::new(Mutex::new(Driver::new(driving))));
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
