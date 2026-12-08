//! Menu declarations shared without waiting on the UI producer.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use manifoldx_sdk::FrameInput;
use pyo3::prelude::*;

use crate::cartography::{Stroke, MAX_STROKES};
use crate::{BRAKE, HANDBRAKE, LEFT, PAUSE, RIGHT, THROTTLE, TURN_LEFT, TURN_RIGHT};

const ENTER: u64 = 1 << 15;
const MENU_CLICK: u32 = 3;
const MENU_KEY: u32 = 4;

#[derive(Clone, Debug, Default)]
pub(super) struct MenuPage {
    pub revision: u32,
    pub page: Option<u32>,
    pub drive: bool,
    pub map: Option<[f64; 4]>,
    pub orbit: Option<[f64; 2]>,
    widgets: Arc<[u64]>,
}

impl MenuPage {
    pub(super) fn action(&self, input: &FrameInput) -> Option<(u32, [f64; 4])> {
        if input.gui_click_present != 0 {
            if let Some(index) = self.widgets.iter().position(|&id| id == input.gui_click) {
                return Some((
                    MENU_CLICK,
                    [f64::from(self.revision), index as f64, 0.0, 0.0],
                ));
            }
        }
        let masks = [
            THROTTLE,
            BRAKE,
            LEFT,
            RIGHT,
            ENTER,
            PAUSE | (1 << 18),
            TURN_LEFT,
            TURN_RIGHT,
            1 << 19,
            1 << 20,
            1 << 21,
            1 << 22,
            1 << 17,
            HANDBRAKE,
            1 << 23,
        ];
        let index = masks.iter().position(|mask| input.pressed & mask != 0)?;
        Some((MENU_KEY, [f64::from(self.revision), index as f64, 0.0, 0.0]))
    }
}

#[derive(Default)]
pub(super) struct MapInk {
    pub roads: Vec<Stroke>,
    pub route: Vec<Stroke>,
}

type PhotoTarget = Option<[f64; 4]>;

type PlacementResponse = Option<(u64, Option<[f64; 2]>)>;

#[pyclass(name = "MenuFeed", frozen)]
pub(super) struct MenuFeed {
    page: Arc<Mutex<MenuPage>>,
    scene_ready: Arc<AtomicBool>,
    placement: Arc<Mutex<PlacementResponse>>,
    photo: Arc<Mutex<PhotoTarget>>,
    ink: Arc<Mutex<Option<Arc<MapInk>>>>,
}

#[pymethods]
impl MenuFeed {
    #[new]
    pub(super) fn new() -> Self {
        Self {
            page: Arc::new(Mutex::new(MenuPage::default())),
            scene_ready: Arc::new(AtomicBool::new(true)),
            placement: Arc::new(Mutex::new(None)),
            photo: Arc::new(Mutex::new(None)),
            ink: Arc::new(Mutex::new(None)),
        }
    }

    #[pyo3(signature = (revision, page, drive, widgets, map=None, orbit=None))]
    fn publish(
        &self,
        revision: u32,
        page: Option<u32>,
        drive: bool,
        widgets: Vec<u64>,
        map: Option<[f64; 4]>,
        orbit: Option<[f64; 2]>,
    ) -> bool {
        if widgets.len() > 128
            || map.is_some_and(|values| {
                !values.iter().all(|coordinate| coordinate.is_finite()) || values[2] <= 0.0
            })
            || orbit.is_some_and(|[pitch, radius]| {
                !pitch.is_finite() || !radius.is_finite() || radius <= 0.0
            })
        {
            return false;
        }
        let mut current = self.page.lock().unwrap();
        if revision <= current.revision {
            return false;
        }
        let retired = std::mem::replace(
            &mut *current,
            MenuPage {
                revision,
                page,
                drive,
                map,
                orbit,
                widgets: widgets.into(),
            },
        );
        drop(current);
        drop(retired);
        true
    }

    pub(super) fn publish_placement(&self, serial: u64, position: Option<[f64; 2]>) {
        *self.placement.lock().unwrap() = Some((serial, position));
    }

    fn publish_minimap(&self, visible: bool, roads: Vec<Stroke>, route: Vec<Stroke>) -> bool {
        if roads.len() > MAX_STROKES
            || route.len() > MAX_STROKES
            || roads
                .iter()
                .chain(&route)
                .flatten()
                .any(|value| !value.is_finite())
        {
            return false;
        }
        *self.ink.lock().unwrap() = visible.then(|| Arc::new(MapInk { roads, route }));
        true
    }

    fn set_photo_target(&self, photo: PhotoTarget) -> bool {
        if photo.is_some_and(|p| !p.iter().all(|v| v.is_finite()) || !(5.0..=90.0).contains(&p[3]))
        {
            return false;
        }
        *self.photo.lock().unwrap() = photo;
        true
    }

    fn set_scene_ready(&self, ready: bool) {
        self.scene_ready.store(ready, Ordering::Release);
    }
}

pub(super) struct MenuLane {
    feed: Arc<Mutex<MenuPage>>,
    scene_ready: Arc<AtomicBool>,
    placement: Arc<Mutex<PlacementResponse>>,
    photo: Arc<Mutex<PhotoTarget>>,
    ink: Arc<Mutex<Option<Arc<MapInk>>>>,
    pub current: MenuPage,
    pub photo_target: PhotoTarget,
    pub map_ink: Option<Arc<MapInk>>,
}

impl MenuLane {
    pub(super) fn new(feed: &MenuFeed) -> Self {
        Self {
            feed: Arc::clone(&feed.page),
            scene_ready: Arc::clone(&feed.scene_ready),
            placement: Arc::clone(&feed.placement),
            photo: Arc::clone(&feed.photo),
            ink: Arc::clone(&feed.ink),
            current: MenuPage::default(),
            photo_target: None,
            map_ink: None,
        }
    }

    pub(super) fn scene_ready(&self) -> bool {
        self.scene_ready.load(Ordering::Acquire)
    }

    pub(super) fn placement(&self, serial: u64) -> Option<Option<[f64; 2]>> {
        let response = self.placement.try_lock().ok()?;
        let (found, position) = (*response)?;
        (found == serial).then_some(position)
    }

    pub(super) fn refresh_ink(&mut self) {
        if let Ok(ink) = self.ink.try_lock() {
            self.map_ink = ink.clone();
        }
    }

    pub(super) fn refresh_photo(&mut self) -> PhotoTarget {
        if let Ok(photo) = self.photo.try_lock() {
            self.photo_target = *photo;
        }
        self.photo_target
    }

    pub(super) fn refresh(&mut self) -> bool {
        let Ok(next) = self.feed.try_lock() else {
            return false;
        };
        if next.revision == self.current.revision {
            return false;
        }
        self.current = next.clone();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_actions_name_the_declared_screen_and_widget_index() {
        let feed = MenuFeed::new();
        assert!(feed.publish(3, Some(1), false, vec![23, 100], None, None));
        assert!(!feed.publish(2, Some(2), true, vec![], None, None));
        let mut lane = MenuLane::new(&feed);
        assert!(lane.refresh());
        assert!(!lane.refresh());
        let mut inputs = FrameInput {
            gui_click_present: 1,
            gui_click: 100,
            ..FrameInput::default()
        };
        assert_eq!(
            lane.current.action(&inputs),
            Some((MENU_CLICK, [3.0, 1.0, 0.0, 0.0]))
        );
        inputs.gui_click_present = 0;
        inputs.pressed = 1 << 18;
        assert_eq!(
            lane.current.action(&inputs),
            Some((MENU_KEY, [3.0, 5.0, 0.0, 0.0]))
        );
    }
}
