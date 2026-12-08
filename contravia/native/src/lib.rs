//! Game-owned input policy for the streaming free-drive desktop window.
mod camera;
mod cartography;
mod facade;
mod facade_detail;
mod facade_portal;
mod menu;

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;

use manifoldx_sdk::{FrameInput, FrameInputV8, FrameOutput, FrameOutputV8, FRAME_POLICY_V8_NAME};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};

const BUTTONS: [&str; 24] = [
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
    "m",
    "Mouse1",
    "q",
    "e",
    "t",
    "Enter",
    "p",
    "Delete",
    "Backspace",
    "Tab",
    "g",
    "r",
    "z",
    "f",
];
const LEFT: u64 = 0b11;
const RIGHT: u64 = 0b11 << 2;
const THROTTLE: u64 = 0b11 << 4;
const BRAKE: u64 = 0b11 << 6;
const HANDBRAKE: u64 = 1 << 8;
const PAUSE: u64 = 1 << 9;
const MAP: u64 = 1 << 10;
const PAN: u64 = 1 << 11;
const TURN_LEFT: u64 = 1 << 12;
const TURN_RIGHT: u64 = 1 << 13;
const TELEPORT: u64 = 1 << 14;
const ROUTE: u64 = 0b11 << 15;
const CLEAR_ROUTE: u64 = 0b11 << 17;
const PLACE_FILTER: u64 = 1 << 19;
const DESCEND: u64 = 1 << 20;
const PHOTO: u64 = 1 << 23;
const RIGHT_CAR: u64 = 1 << 21;
const REQUEST_ROUTE: u32 = 1;
const REMOVE_ROUTE: u32 = 2;
const START_FROM_MAP: u32 = 5;
const PREPARE_TELEPORT: u32 = 6;
const MAP_PLACE: u32 = 7;
const MAP_FILTER: u32 = 8;
const AIM_PHOTO: u32 = 9;
const CANCEL_PHOTO: u32 = 10;
const PHOTO_PREVIEW_PAGE: u32 = 6;
const PHOTO_CAPTURE_PAGE: u32 = 7;
const PHOTO_REFRAME_PAGE: u32 = 8;
const DRIVE_VIEW: u32 = 1;
const PAUSE_VIEW: u32 = 2;
const MAP_VIEW: u32 = 3;
const FLIGHT_VIEW: u32 = 4;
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

struct View {
    map: Option<camera::MapCamera>,
    flight: Option<camera::Flight>,
    pose: camera::Pose,
}

impl View {
    fn open(&mut self, centre: [f64; 2], ground: f64) {
        let mut map = camera::MapCamera::new(centre);
        map.ground = ground;
        self.flight = Some(camera::Flight::new(self.pose, map.pose()));
        self.map = Some(map);
    }

    fn close(&mut self, chase: camera::Pose) {
        self.map = None;
        self.flight = Some(camera::Flight::new(self.pose, chase));
    }

    fn update(
        &mut self,
        input: &FrameInput,
        chase: camera::Pose,
        output: &mut FrameOutput,
        origin: [f64; 2],
        ready: bool,
        ground: Option<&camera::MapGround>,
    ) {
        let held = |mask| f64::from(u8::from(input.held & mask != 0));
        if let Some(map) = self.map.as_mut() {
            let motion = [held(RIGHT) - held(LEFT), held(THROTTLE) - held(BRAKE)];
            map.update(
                input,
                held(PAN) != 0.0,
                motion,
                held(TURN_RIGHT) - held(TURN_LEFT),
            );
            if let Some(ground) = ground {
                map.ground = ground.at(map.centre);
            }
        }
        let destination = self.map.map_or(chase, camera::MapCamera::pose);
        if let Some(flight) = self.flight.as_mut() {
            let (pose, done) = flight.step(destination, input.dt, ready || self.map.is_some());
            self.pose = pose;
            if !done {
                if let Some(query) = input.contact_query {
                    let [x, _, z] = self.pose.eye;
                    let mut sample = manifoldx_sdk::ContactSample::default();
                    // The desktop owner keeps this snapshot pinned for the policy call.
                    unsafe {
                        query(
                            input.contact_context,
                            x,
                            z,
                            f64::NAN,
                            f64::INFINITY,
                            &mut sample,
                        )
                    };
                    if sample.flags & 1 != 0 {
                        self.pose.eye[1] = self.pose.eye[1].max(sample.height + 1.5);
                    }
                }
            }
            if done {
                self.flight = None;
            }
        } else {
            self.pose = destination;
        }
        let stretch = self.map.map_or(1.0, camera::MapCamera::stretch);
        let far = self.map.map_or(15_000.0, camera::MapCamera::far);
        self.pose.write(output, origin, stretch, far);
    }
}

#[derive(Default)]
struct Actions {
    serial: u64,
    pending: Option<(u32, [f64; 4])>,
    queued: Option<(u32, [f64; 4])>,
}

impl Actions {
    fn write(&mut self, ack: u64, next: Option<(u32, [f64; 4])>, output: &mut FrameOutput) {
        if ack >= self.serial {
            self.pending = None;
        }
        if next.is_some() {
            self.queued = next;
        }
        if self.pending.is_none() {
            if let Some(request) = self.queued.take() {
                self.pending = Some(request);
                self.serial += 1;
            }
        }
        if let Some((kind, data)) = self.pending {
            output.action_id = self.serial;
            output.action_kind = kind;
            output.action_data = data;
        }
    }
}

struct Policy {
    driver: Driver,
    view: Option<View>,
    chase: camera::Chase,
    actions: Actions,
    menu: Option<menu::MenuLane>,
    orbit_yaw: Option<f64>,
    relocation_serial: u64,
    relocation: Option<[f64; 4]>,
    prepare_teleport: bool,
    pending_teleport: Option<(f64, Option<u64>)>,
    // Driving page, pause page, pause button, resume button.
    pages: Option<(u32, u32, u64, u64)>,
    map_page: Option<u32>,
    map_ground: Option<camera::MapGround>,
    capture_id: u64,
    capture_pending: bool,
    photo_view: Option<camera::PhotoView>,
    minimap: cartography::Minimap,
}

impl Policy {
    fn step(&mut self, input: &FrameInput) -> FrameOutput {
        if let Some(menu) = self.menu.as_mut() {
            if menu.refresh() {
                self.driver = Driver::new(menu.current.drive);
                if let Some([x, z, height, yaw]) = menu.current.map {
                    let map = camera::MapCamera {
                        centre: [x, z],
                        height,
                        yaw,
                        ground: self.map_ground.as_ref().map_or(0.0, |grid| grid.at([x, z])),
                    };
                    self.view = Some(View {
                        map: Some(map),
                        flight: None,
                        pose: map.pose(),
                    });
                }
            }
            if let Some(page) = menu.current.page {
                let mut output = FrameOutput {
                    set_gui_page: 1,
                    gui_page: page,
                    ..FrameOutput::default()
                };
                if input.vehicle_present != 0 {
                    let pose = if let Some([pitch, radius]) = menu.current.orbit {
                        let [x, _, z] = input.vehicle_position;
                        let initial = self.orbit_yaw.unwrap_or_else(|| {
                            let [qx, qy, qz, qw] = input.vehicle_rotation;
                            (2.0 * (qx * qz - qw * qy)).atan2(1.0 - 2.0 * (qy * qy + qz * qz))
                        });
                        let delta = if input.held & PAN != 0 {
                            input.pointer_delta[0] * 0.01
                        } else {
                            0.35 * input.dt.clamp(0.0, 0.05)
                        };
                        let yaw = initial + delta;
                        self.orbit_yaw = Some(yaw);
                        camera::Pose::orbit(x, input.vehicle_ground_height, z, yaw, pitch, radius)
                    } else {
                        self.orbit_yaw = None;
                        self.chase.step(input)
                    };
                    pose.write(&mut output, input.scene_origin, 1.0, 15_000.0);
                    output.set_terrain_focus = 1;
                    output.terrain_focus = [
                        input.vehicle_position[0],
                        input.vehicle_position[2],
                        input.vehicle_ground_height,
                        f64::from(output.fov),
                        f64::from(output.far),
                    ];
                }
                self.actions
                    .write(input.action_ack, menu.current.action(input), &mut output);
                return output;
            }
        }
        let mut input = *input;
        if let Some((_, _, pause, resume)) = self.pages {
            let action = if self.driver.driving { pause } else { resume };
            if input.gui_click_present != 0 && input.gui_click == action {
                input.pressed |= PAUSE;
            }
        }
        let chase = self.chase.step(&input);
        if self.relocation.is_some() && input.relocation_complete == self.relocation_serial {
            self.relocation = None;
            if let Some(view) = self.view.as_mut().filter(|view| view.map.is_some()) {
                view.close(chase);
            }
        }
        let mut clear_route = input.pressed & CLEAR_ROUTE != 0;
        if let Some((yaw, Some(serial))) = self.pending_teleport {
            if let Some(response) = self.menu.as_ref().and_then(|menu| menu.placement(serial)) {
                self.pending_teleport = None;
                if let Some([x, z]) = response {
                    self.relocation_serial += 1;
                    self.relocation = Some([x, z, f64::NAN, yaw]);
                    clear_route = true;
                }
            }
        }
        let mut start_from_map = None;
        let mut prepare_teleport = None;
        if input.pressed & TELEPORT != 0
            && self.relocation.is_none()
            && self.pending_teleport.is_none()
        {
            if let Some(map) = self.view.as_ref().and_then(|view| view.map) {
                let [x, z] = map.centre;
                let yaw = std::f64::consts::FRAC_PI_2 + map.yaw;
                if input.vehicle_present != 0 {
                    if self.prepare_teleport {
                        self.pending_teleport = Some((yaw, None));
                        prepare_teleport = Some((PREPARE_TELEPORT, [x, z, yaw, 0.0]));
                    } else {
                        self.relocation_serial += 1;
                        clear_route = true;
                        self.relocation = Some([x, z, f64::NAN, yaw]);
                    }
                } else {
                    start_from_map = Some((START_FROM_MAP, [x, z, yaw, map.height]));
                }
            }
        }
        let map_open = self.view.as_ref().is_some_and(|view| view.map.is_some());
        let map_action = input.vehicle_present != 0 && input.pressed & MAP != 0;
        if self.relocation.is_none()
            && self.pending_teleport.is_none()
            && map_open
            && (map_action || input.pressed & (PAUSE | DESCEND) != 0)
        {
            self.view.as_mut().unwrap().close(chase);
            input.pressed &= !PAUSE;
        } else if self.relocation.is_none() && self.pending_teleport.is_none() && map_action {
            let [x, _, z] = input.vehicle_position;
            self.view
                .get_or_insert(View {
                    map: None,
                    flight: None,
                    pose: chase,
                })
                .open(
                    [x, z],
                    self.map_ground.as_ref().map_or(0.0, |grid| grid.at([x, z])),
                );
            self.driver = Driver::new(self.driver.driving);
        }
        let suspended = self
            .view
            .as_ref()
            .is_some_and(|view| view.map.is_some() || view.flight.is_some());
        if self.relocation.is_none()
            && self.driver.driving
            && !suspended
            && input.vehicle_present != 0
            && input.pressed & RIGHT_CAR != 0
        {
            let [x, _, z] = input.vehicle_position;
            let [qx, qy, qz, qw] = input.vehicle_rotation;
            let yaw = (2.0 * (qx * qz - qw * qy)).atan2(1.0 - 2.0 * (qy * qy + qz * qz));
            self.relocation_serial += 1;
            self.relocation = Some([x, z, input.vehicle_ground_height, yaw]);
        }
        let mut output = if suspended {
            FrameOutput::default()
        } else {
            self.driver.step(&input)
        };
        if let Some(relocation) = self.relocation {
            output.relocate = self.relocation_serial;
            output.relocation = relocation;
        }
        if self.relocation.is_some() || self.pending_teleport.is_some() {
            input.held = 0;
            input.wheel = [0.0; 2];
        }
        let ready = self.menu.as_ref().is_none_or(menu::MenuLane::scene_ready);
        if let Some(view) = self.view.as_mut() {
            view.update(
                &input,
                chase,
                &mut output,
                input.scene_origin,
                ready,
                self.map_ground.as_ref(),
            );
        } else if input.vehicle_present != 0 {
            chase.write(&mut output, input.scene_origin, 1.0, 15_000.0);
        }
        let route = if input.vehicle_present != 0 {
            if clear_route {
                Some((REMOVE_ROUTE, [0.0; 4]))
            } else if self.relocation.is_none() && input.pressed & ROUTE != 0 {
                self.view.as_ref().and_then(|view| view.map).map(|map| {
                    let [x, _, z] = input.vehicle_position;
                    (REQUEST_ROUTE, [x, z, map.centre[0], map.centre[1]])
                })
            } else {
                None
            }
        } else {
            None
        };
        let place = self
            .view
            .as_ref()
            .and_then(|view| view.map)
            .and_then(|map| {
                let [x, z] = map.centre;
                if input.pressed & PHOTO != 0 {
                    Some((MAP_PLACE, [x, z, map.height, map.yaw]))
                } else if input.pressed & PLACE_FILTER != 0 {
                    Some((MAP_FILTER, [0.0; 4]))
                } else {
                    None
                }
            });
        let photo = (!suspended
            && self.driver.driving
            && input.vehicle_present != 0
            && input.pressed & PHOTO != 0)
            .then_some((AIM_PHOTO, [0.0; 4]));
        let next = if self.pending_teleport.is_some() {
            prepare_teleport
        } else {
            start_from_map.or(place).or(route).or(photo)
        };
        self.actions.write(input.action_ack, next, &mut output);
        if output.action_kind == PREPARE_TELEPORT {
            if let Some((_, serial)) = &mut self.pending_teleport {
                *serial = Some(output.action_id);
            }
        }
        if output.set_camera != 0 {
            output.view_tag = if self.driver.driving {
                DRIVE_VIEW
            } else {
                PAUSE_VIEW
            };
            let mut focus = [
                input.vehicle_position[0],
                input.vehicle_ground_height,
                input.vehicle_position[2],
            ];
            if let Some(view) = self.view.as_ref() {
                if let Some(map) = view.map {
                    output.view_tag = MAP_VIEW;
                    output.view_data = [
                        map.centre[0],
                        map.centre[1],
                        map.height,
                        map.yaw,
                        camera::map_scale(map.height, input.size[1]),
                    ];
                    focus = [map.centre[0], map.height, map.centre[1]];
                }
                if view.flight.is_some() {
                    if view.map.is_none() {
                        output.view_tag = FLIGHT_VIEW;
                    }
                    output.view_data[4] =
                        camera::map_scale(view.pose.height_above_target(), input.size[1]);
                    focus = view.pose.eye;
                }
            }
            let [x, height, z] = focus;
            output.set_terrain_focus = 1;
            output.terrain_focus = [x, z, height, f64::from(output.fov), f64::from(output.far)];
        }
        if let Some(page) = self
            .map_page
            .filter(|_| self.view.as_ref().is_some_and(|view| view.map.is_some()))
        {
            output.set_gui_page = 1;
            output.gui_page = page;
        } else if let Some((drive, pause, _, _)) = self.pages {
            output.set_gui_page = 1;
            output.gui_page = if self.driver.driving { drive } else { pause };
        }
        output
    }

    fn desktop_step(&mut self, input: &FrameInputV8) -> FrameOutputV8 {
        let mut output = FrameOutputV8::default();
        if let Some(([x, y, z, fov], bounds)) =
            self.menu.as_mut().and_then(menu::MenuLane::refresh_photo)
        {
            let base = &input.base;
            let photo = self
                .photo_view
                .get_or_insert_with(|| camera::PhotoView::new(base, [x, y, z], fov));
            if !self.capture_pending {
                photo.adjust(base);
            }
            let (pose, fov, framed) = photo.composition(bounds, base.size);
            pose.write(&mut output.base, base.scene_origin, 1.0, 15_000.0);
            output.base.fov = fov as f32;
            output.base.set_gui_page = 1;
            output.base.gui_page = if framed {
                PHOTO_PREVIEW_PAGE
            } else {
                PHOTO_REFRAME_PAGE
            };
            let cancel = !self.capture_pending && base.pressed & PAUSE != 0;
            if !self.capture_pending
                && framed
                && !cancel
                && input.capture_supported != 0
                && base.pressed & HANDBRAKE != 0
            {
                self.capture_id += 1;
                self.capture_pending = true;
            }
            if self.capture_pending && input.capture_ack < self.capture_id {
                output.capture_id = self.capture_id;
                output.base.gui_page = PHOTO_CAPTURE_PAGE;
            }
            output.base.set_terrain_focus = 1;
            output.base.terrain_focus = [
                base.vehicle_position[0],
                base.vehicle_position[2],
                base.vehicle_ground_height,
                fov,
                15_000.0,
            ];
            self.actions.write(
                base.action_ack,
                cancel.then_some((CANCEL_PHOTO, [0.0; 4])),
                &mut output.base,
            );
            return output;
        }
        self.capture_pending = false;
        self.photo_view = None;
        let base = &input.base;
        output.base = self.step(base);
        if let Some(menu) = self.menu.as_mut() {
            menu.refresh_ink();
        }
        if base.vehicle_present != 0 && matches!(output.base.view_tag, DRIVE_VIEW | FLIGHT_VIEW) {
            if let Some(menu) = &self.menu {
                if let Some(ink) = &menu.map_ink {
                    self.minimap
                        .paint(base, &mut output, &ink.roads, &menu.route_points);
                }
            }
        } else if base.vehicle_present != 0 && output.base.view_tag == MAP_VIEW {
            if let Some(view) = &self.view {
                if let Some(menu) = &self.menu {
                    let vertical = f64::from(output.base.vertical_scale);
                    cartography::map_route(
                        &mut output,
                        view.pose,
                        base.size,
                        vertical,
                        &menu.route_points,
                    );
                }
                let [x, _, z] = base.vehicle_position;
                let y = base.vehicle_ground_height * f64::from(output.base.vertical_scale);
                let [fx, fz] = cartography::heading(base);
                if let (Some(point), Some(tip)) = (
                    view.pose.pixel([x, y, z], base.size),
                    view.pose
                        .pixel([x + fx * 10.0, y, z + fz * 10.0], base.size),
                ) {
                    let (dx, dy) = (tip[0] - point[0], tip[1] - point[1]);
                    let len = dx.hypot(dy);
                    if len > 1e-6 {
                        cartography::arrow(
                            &mut output,
                            point,
                            [dx / len, dy / len],
                            f64::from(base.size[1]) / 720.0,
                            [0.78, 0.20, 0.14, 1.0],
                        );
                    }
                }
            }
        }
        output
    }
}

unsafe extern "C" fn reduce(
    context: *mut c_void,
    input: *const FrameInputV8,
    output: *mut FrameOutputV8,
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
    *output = state.desktop_step(input);
    0
}

unsafe extern "C" fn release(capsule: *mut pyo3::ffi::PyObject) {
    let context = unsafe { pyo3::ffi::PyCapsule_GetContext(capsule) };
    if !context.is_null() {
        drop(unsafe { Box::from_raw(context.cast::<Mutex<Policy>>()) });
    }
}

#[pyfunction]
#[pyo3(signature = (driving=true, pages=None, menu=None, map_page=None, prepare_teleport=false, map_ground=None))]
fn frame_policy<'py>(
    py: Python<'py>,
    driving: bool,
    pages: Option<(u32, u32, u64, u64)>,
    menu: Option<&menu::MenuFeed>,
    map_page: Option<u32>,
    prepare_teleport: bool,
    map_ground: Option<([f64; 2], f64, [usize; 2], &[u8])>,
) -> PyResult<(Bound<'py, PyCapsule>, [&'static str; 24])> {
    let map_ground = map_ground
        .map(|(origin, step, shape, samples)| {
            camera::MapGround::new(origin, step, shape, samples)
                .ok_or_else(|| PyValueError::new_err("invalid map terrain grid"))
        })
        .transpose()?;
    let pointer = NonNull::new(reduce as *mut c_void).unwrap();
    let capsule = unsafe {
        PyCapsule::new_with_pointer_and_destructor(
            py,
            pointer,
            FRAME_POLICY_V8_NAME,
            Some(release),
        )?
    };
    let state = Box::into_raw(Box::new(Mutex::new(Policy {
        driver: Driver::new(driving),
        view: None,
        chase: camera::Chase::default(),
        actions: Actions::default(),
        menu: menu.map(menu::MenuLane::new),
        orbit_yaw: None,
        relocation_serial: 0,
        relocation: None,
        prepare_teleport: prepare_teleport && menu.is_some(),
        pending_teleport: None,
        pages,
        map_page,
        map_ground,
        capture_id: 0,
        capture_pending: false,
        photo_view: None,
        minimap: cartography::Minimap::default(),
    })));
    if let Err(error) = capsule.set_context(state.cast()) {
        drop(unsafe { Box::from_raw(state) });
        return Err(error);
    }
    Ok((capsule, BUTTONS))
}

#[pymodule(gil_used = false)]
fn _contravia_frame(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<menu::MenuFeed>()?;
    module.add_function(wrap_pyfunction!(facade::facade_vertices, module)?)?;
    module.add_function(wrap_pyfunction!(facade_portal::portal_contact, module)?)?;
    module.add_function(wrap_pyfunction!(frame_policy, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_and_resume_select_the_game_pages_on_click() {
        let mut policy = Policy {
            driver: Driver::new(true),
            view: None,
            chase: camera::Chase::default(),
            actions: Actions::default(),
            menu: None,
            orbit_yaw: None,
            relocation_serial: 0,
            relocation: None,
            prepare_teleport: false,
            pending_teleport: None,
            pages: Some((1, 2, 10, 20)),
            map_page: None,
            map_ground: None,
            capture_id: 0,
            capture_pending: false,
            photo_view: None,
            minimap: cartography::Minimap::default(),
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
    fn map_teleport_keeps_a_stable_request_until_contact_acknowledges_it() {
        let mut policy = Policy {
            driver: Driver::new(true),
            view: None,
            chase: camera::Chase::default(),
            actions: Actions::default(),
            menu: None,
            orbit_yaw: None,
            relocation_serial: 0,
            relocation: None,
            prepare_teleport: false,
            pending_teleport: None,
            pages: None,
            map_page: None,
            map_ground: None,
            capture_id: 0,
            capture_pending: false,
            photo_view: None,
            minimap: cartography::Minimap::default(),
        };
        let mut input = FrameInput {
            pressed: MAP,
            vehicle_present: 1,
            vehicle_position: [1.0, 0.0, 2.0],
            vehicle_rotation: [0.0, 0.0, 0.0, 1.0],
            ..FrameInput::default()
        };
        let opening = policy.step(&input);
        assert_eq!(opening.drive, 0);
        assert_eq!(opening.set_terrain_focus, 1);
        let [x, y, z] = policy.view.as_ref().unwrap().pose.eye;
        assert_eq!(&opening.terrain_focus[..3], &[x, z, y]);
        input.pressed = 0;
        input.dt = 0.05;
        let mapped = (0..80).map(|_| policy.step(&input)).last().unwrap();
        assert_eq!(
            &mapped.terrain_focus[..3],
            &[1.0, 2.0, camera::MapCamera::new([1.0, 2.0]).height]
        );
        input.pressed = TELEPORT;
        let requested = policy.step(&input);
        assert_eq!(requested.relocate, 1);
        assert_eq!(&requested.relocation[..2], &[1.0, 2.0]);
        input.pressed = 0;
        assert_eq!(policy.step(&input).relocate, 1);
        input.relocation_complete = 1;
        let descending = policy.step(&input);
        assert_eq!(
            (descending.relocate, descending.drive, descending.set_camera),
            (0, 0, 1)
        );
    }

    #[test]
    fn mapped_solid_teleport_waits_for_the_worker_position() {
        let feed = menu::MenuFeed::new();
        let mut policy = Policy {
            driver: Driver::new(true),
            view: None,
            chase: camera::Chase::default(),
            actions: Actions::default(),
            menu: Some(menu::MenuLane::new(&feed)),
            orbit_yaw: None,
            relocation_serial: 0,
            relocation: None,
            prepare_teleport: true,
            pending_teleport: None,
            pages: None,
            map_page: None,
            map_ground: None,
            capture_id: 0,
            capture_pending: false,
            photo_view: None,
            minimap: cartography::Minimap::default(),
        };
        let mut input = FrameInput {
            vehicle_present: 1,
            size: [800, 600],
            vehicle_position: [1.0, 0.0, 2.0],
            vehicle_rotation: [0.0, 0.0, 0.0, 1.0],
            pressed: MAP,
            ..FrameInput::default()
        };
        policy.step(&input);
        input.pressed = TELEPORT;
        let request = policy.step(&input);
        assert_eq!(
            (request.action_kind, request.relocate),
            (PREPARE_TELEPORT, 0)
        );
        input.pressed = MAP;
        assert_eq!(policy.step(&input).view_tag, MAP_VIEW);
        feed.publish_placement(request.action_id + 1, Some([500.0, 600.0]));
        assert_eq!(policy.step(&input).relocate, 0);
        feed.publish_placement(request.action_id, Some([4.0, 5.0]));
        input.action_ack = request.action_id;
        input.pressed = 0;
        let resolved = policy.step(&input);
        assert_eq!(resolved.relocate, 1);
        assert_eq!(&resolved.relocation[..2], &[4.0, 5.0]);
        assert_eq!(resolved.view_tag, MAP_VIEW);
        input.relocation_complete = 1;
        assert_eq!(policy.step(&input).relocate, 0);
    }

    #[test]
    fn righting_the_car_preserves_the_deck_height_and_chase_view() {
        let mut policy = Policy {
            driver: Driver::new(true),
            view: None,
            chase: camera::Chase::default(),
            actions: Actions::default(),
            menu: None,
            orbit_yaw: None,
            relocation_serial: 0,
            relocation: None,
            prepare_teleport: false,
            pending_teleport: None,
            pages: None,
            map_page: None,
            map_ground: None,
            capture_id: 0,
            capture_pending: false,
            photo_view: None,
            minimap: cartography::Minimap::default(),
        };
        let mut input = FrameInput {
            pressed: RIGHT_CAR,
            vehicle_present: 1,
            vehicle_position: [4.0, 9.0, 8.0],
            vehicle_rotation: [0.0, 0.0, 0.0, 1.0],
            vehicle_ground_height: 7.0,
            ..FrameInput::default()
        };
        let righted = policy.step(&input);
        assert_eq!(righted.relocate, 1);
        assert_eq!(righted.relocation, [4.0, 8.0, 7.0, 0.0]);
        assert_eq!(righted.view_tag, DRIVE_VIEW);
        assert_eq!(righted.action_id, 0);
        input.pressed = 0;
        input.relocation_complete = 1;
        let resumed = policy.step(&input);
        assert_eq!(
            (resumed.drive, resumed.relocate, resumed.view_tag),
            (1, 0, DRIVE_VIEW)
        );
    }

    #[test]
    fn a_map_opened_before_driving_requests_a_start_instead_of_relocation() {
        let map = camera::MapCamera::new([12.0, 34.0]);
        let mut policy = Policy {
            driver: Driver::new(false),
            view: Some(View {
                map: Some(map),
                flight: None,
                pose: map.pose(),
            }),
            chase: camera::Chase::default(),
            actions: Actions::default(),
            menu: None,
            orbit_yaw: None,
            relocation_serial: 0,
            relocation: None,
            prepare_teleport: false,
            pending_teleport: None,
            pages: None,
            map_page: Some(4),
            map_ground: None,
            capture_id: 0,
            capture_pending: false,
            photo_view: None,
            minimap: cartography::Minimap::default(),
        };
        let input = FrameInput {
            pressed: TELEPORT,
            size: [800, 600],
            ..FrameInput::default()
        };
        let output = policy.step(&input);
        assert_eq!((output.gui_page, output.drive, output.relocate), (4, 0, 0));
        assert_eq!((output.action_id, output.action_kind), (1, START_FROM_MAP));
        assert_eq!(&output.action_data[..2], &[12.0, 34.0]);
    }

    #[test]
    fn route_actions_repeat_until_acknowledged_and_deliver_a_later_clear() {
        let mut policy = Policy {
            driver: Driver::new(true),
            view: None,
            chase: camera::Chase::default(),
            actions: Actions::default(),
            menu: None,
            orbit_yaw: None,
            relocation_serial: 0,
            relocation: None,
            prepare_teleport: false,
            pending_teleport: None,
            pages: None,
            map_page: None,
            map_ground: None,
            capture_id: 0,
            capture_pending: false,
            photo_view: None,
            minimap: cartography::Minimap::default(),
        };
        let mut input = FrameInput {
            pressed: MAP,
            vehicle_present: 1,
            vehicle_position: [120.0, 0.0, 230.0],
            ..FrameInput::default()
        };
        policy.step(&input);
        input.pressed = ROUTE;
        let route = policy.step(&input);
        assert_eq!((route.action_id, route.action_kind), (1, REQUEST_ROUTE));
        assert_eq!(route.action_data, [120.0, 230.0, 120.0, 230.0]);
        input.pressed = CLEAR_ROUTE;
        assert_eq!(policy.step(&input).action_kind, REQUEST_ROUTE);
        input.pressed = 0;
        input.action_ack = 1;
        let clear = policy.step(&input);
        assert_eq!((clear.action_id, clear.action_kind), (2, REMOVE_ROUTE));
        input.action_ack = 2;
        assert_eq!(policy.step(&input).action_id, 0);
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
