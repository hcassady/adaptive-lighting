"""Tests for `dim_to_warm`: a color temperature that follows each light's brightness."""

import asyncio
from itertools import pairwise
from unittest.mock import patch

import pytest
from homeassistant.components.adaptive_lighting.adaptation_utils import (
    LightControlAttributes,
)
from homeassistant.components.adaptive_lighting.color_and_brightness import (
    color_temperature_to_planckian_xy,
    dim_to_warm_kelvin,
)
from homeassistant.components.adaptive_lighting.const import (
    ATTR_ADAPTIVE_LIGHTING_MANAGER,
    CONF_ADAPT_ONLY_ON_BARE_TURN_ON,
    CONF_AUTORESET_CONTROL,
    CONF_DETECT_NON_HA_CHANGES,
    CONF_DIM_TO_WARM,
    CONF_INITIAL_TRANSITION,
    CONF_INTERCEPT,
    CONF_MAX_BRIGHTNESS,
    CONF_MAX_COLOR_TEMP,
    CONF_MIN_BRIGHTNESS,
    CONF_MIN_COLOR_TEMP,
    CONF_MULTI_LIGHT_INTERCEPT,
    CONF_ONLY_ONCE,
    CONF_PREFER_RGB_COLOR,
    CONF_SEND_SPLIT_DELAY,
    CONF_SEPARATE_TURN_ON_COMMANDS,
    CONF_TAKE_OVER_CONTROL_MODE,
    CONF_TRANSITION,
    CONF_USE_XY_FOR_COLOR_TEMP,
    DOMAIN,
    TakeOverControlMode,
)
from homeassistant.components.light import (
    ATTR_BRIGHTNESS,
    ATTR_BRIGHTNESS_STEP,
    ATTR_COLOR_TEMP_KELVIN,
    ATTR_RGB_COLOR,
    ATTR_TRANSITION,
    ATTR_XY_COLOR,
    SERVICE_TURN_OFF,
    SERVICE_TURN_ON,
    ColorMode,
    LightEntity,
    LightEntityFeature,
)
from homeassistant.components.light import DATA_COMPONENT as LIGHT_COMPONENT
from homeassistant.components.light import DOMAIN as LIGHT_DOMAIN
from homeassistant.components.switch import DOMAIN as SWITCH_DOMAIN
from homeassistant.const import ATTR_ENTITY_ID, CONF_LIGHTS
from homeassistant.core import Context
from homeassistant.setup import async_setup_component
from homeassistant.util.color import color_temperature_to_rgb

from .test_switch import _call_light, setup_switch

KELVIN = 4000  # Adaptive color temperature at 100% brightness, all day
STRENGTH = 50
MODULE = "homeassistant.components.adaptive_lighting.switch"


def warm(brightness: int) -> int:
    """Color temperature that belongs to a brightness (0-255)."""
    return dim_to_warm_kelvin(KELVIN, 100 * brightness / 255, STRENGTH)


class _RecordingLight(LightEntity):
    """Record what reaches the driver and return to the last brightness when turned on."""

    _attr_should_poll = False
    _attr_supported_features = LightEntityFeature.TRANSITION
    _attr_min_color_temp_kelvin = 2000
    _attr_max_color_temp_kelvin = 6500

    def __init__(self, name, *, is_on=True, brightness=255, mode=ColorMode.COLOR_TEMP):
        self._attr_name = name
        self._attr_is_on = is_on
        self._attr_brightness = brightness
        self._attr_color_mode = mode
        self._attr_supported_color_modes = {mode}
        self._attr_color_temp_kelvin = KELVIN
        self.commands = []

    async def async_turn_on(self, **kwargs):
        # HA before 2026.3 adds a legacy key in mireds.
        self.commands.append({k: v for k, v in kwargs.items() if k != "color_temp"})
        self._attr_is_on = True
        for attr in (
            ATTR_BRIGHTNESS,
            ATTR_COLOR_TEMP_KELVIN,
            ATTR_RGB_COLOR,
            ATTR_XY_COLOR,
        ):
            if attr in kwargs:
                setattr(self, f"_attr_{attr}", kwargs[attr])
        self.async_write_ha_state()

    async def async_turn_off(self, **kwargs):  # noqa: ARG002
        self._attr_is_on = False
        self.async_write_ha_state()

    def report(self, **attributes):
        """Report a change that was made outside of Home Assistant."""
        for attr, value in attributes.items():
            setattr(self, f"_attr_{attr}", value)
        self.async_set_context(Context())
        self.async_write_ha_state()


@pytest.fixture(autouse=True)
def _no_delay():
    with patch(f"{MODULE}.DIM_TO_WARM_DELAY", 0):
        yield


@pytest.fixture
async def cleanup(hass):
    """Stop the timers that outlive a test."""
    yield
    manager = hass.data[DOMAIN][ATTR_ADAPTIVE_LIGHTING_MANAGER]
    for timers in (manager.auto_reset_manual_control_timers, manager.transition_timers):
        for timer in timers.values():
            timer.cancel()


async def _setup(hass, *lights, **options):
    """Set up the lights and a profile whose adaptive targets don't move."""
    assert await async_setup_component(hass, LIGHT_DOMAIN, {})
    await hass.data[LIGHT_COMPONENT].async_add_entities(lights)
    _, switch = await setup_switch(
        hass,
        {
            CONF_LIGHTS: [light.entity_id for light in lights],
            CONF_INTERCEPT: True,
            CONF_DIM_TO_WARM: STRENGTH,
            CONF_TAKE_OVER_CONTROL_MODE: TakeOverControlMode.PAUSE_CHANGED.value,
            CONF_DETECT_NON_HA_CHANGES: False,
            CONF_MIN_BRIGHTNESS: 100,
            CONF_MAX_BRIGHTNESS: 100,
            CONF_MIN_COLOR_TEMP: KELVIN,
            CONF_MAX_COLOR_TEMP: KELVIN,
            CONF_INITIAL_TRANSITION: 0,
            CONF_TRANSITION: 0,
            CONF_SEND_SPLIT_DELAY: 0,
            **options,
        },
    )
    await _settle(hass, switch)
    for light in lights:
        light.commands.clear()
    return switch


async def _settle(hass, switch):
    """Wait for the follow-ups, which run in timers that Home Assistant doesn't track."""
    await hass.async_block_till_done()
    while timers := list(switch.manager.dim_to_warm_timers.values()):
        await asyncio.gather(*(timer.task for timer in timers), return_exceptions=True)
        await hass.async_block_till_done()


async def _interval(hass, switch):
    await switch._async_update_at_interval_action()
    await _settle(hass, switch)


@pytest.mark.parametrize(
    ("kelvin", "brightness_pct", "strength", "expected"),
    [
        (5000, 100, 50, 5000),
        (5000, 50, 50, 3889),
        (5000, 12.5, 50, 3333),
        (5000, 1, 50, 3333),
        (3000, 50, 50, 2333),
        (3000, 12.5, 50, 2000),
        (3000, 12.5, 0, 3000),
        (4000, 12.5, 100, 2000),
    ],
)
def test_dim_to_warm_kelvin(kelvin, brightness_pct, strength, expected):
    assert dim_to_warm_kelvin(kelvin, brightness_pct, strength) == expected


def test_dim_to_warm_is_linear_in_mireds():
    mireds = [1e6 / dim_to_warm_kelvin(4000, pct, 60) for pct in (30, 50, 70, 90)]
    steps = [a - b for a, b in pairwise(mireds)]
    assert steps == pytest.approx([steps[0]] * 3, abs=0.2)


async def test_disabled_by_default(hass):
    light = _RecordingLight("light")
    switch = await _setup(hass, light, **{CONF_DIM_TO_WARM: 0})
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=64)
    light.report(brightness=30)
    await _settle(hass, switch)
    assert light.commands == [{ATTR_BRIGHTNESS: 64}]
    await _interval(hass, switch)
    assert light.color_temp_kelvin == KELVIN


async def test_dimming_adds_color_and_brightness_stays_until_off(hass):
    """One command dims and warms, and only an off/on cycle resumes the brightness."""
    light = _RecordingLight("light")
    switch = await _setup(hass, light)

    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=64)
    await _settle(hass, switch)
    assert light.commands == [{ATTR_BRIGHTNESS: 64, ATTR_COLOR_TEMP_KELVIN: warm(64)}]
    assert warm(64) < KELVIN
    assert (
        switch.manager.get_manual_control_attributes(light.entity_id)
        == LightControlAttributes.BRIGHTNESS
    )

    for _ in range(2):
        await _interval(hass, switch)
        assert (light.brightness, light.color_temp_kelvin) == (64, warm(64))

    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=200)
    await _settle(hass, switch)
    assert (light.brightness, light.color_temp_kelvin) == (200, warm(200))

    await _call_light(hass, SERVICE_TURN_OFF, light.entity_id)
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id)
    await _settle(hass, switch)
    assert (light.brightness, light.color_temp_kelvin) == (255, KELVIN)


async def test_timeout_resumes_adaptive_brightness_and_color(hass, cleanup):
    light = _RecordingLight("light")
    switch = await _setup(hass, light, **{CONF_AUTORESET_CONTROL: 3600})
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=64)
    await _settle(hass, switch)
    assert light.color_temp_kelvin == warm(64)

    timer = switch.manager.auto_reset_manual_control_timers[light.entity_id]
    await timer.callback()
    await _settle(hass, switch)
    assert (light.brightness, light.color_temp_kelvin) == (255, KELVIN)


async def test_adaptive_brightness_sets_the_color(hass):
    light = _RecordingLight("light", is_on=False)
    await _setup(hass, light, **{CONF_MIN_BRIGHTNESS: 30, CONF_MAX_BRIGHTNESS: 30})
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id)
    await hass.async_block_till_done()
    brightness = round(255 * 0.3)
    assert light.commands[0] == {
        ATTR_BRIGHTNESS: brightness,
        ATTR_COLOR_TEMP_KELVIN: warm(brightness),
    }


async def test_turn_on_at_requested_brightness(hass):
    """The first command has the right color, so the light doesn't flash."""
    light = _RecordingLight("light", is_on=False)
    switch = await _setup(hass, light, **{CONF_ADAPT_ONLY_ON_BARE_TURN_ON: True})
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=64)
    await _settle(hass, switch)
    assert light.commands[0] == {
        ATTR_BRIGHTNESS: 64,
        ATTR_COLOR_TEMP_KELVIN: warm(64),
    }
    assert (light.brightness, light.color_temp_kelvin) == (64, warm(64))


async def test_color_only_profile_uses_each_last_brightness(hass):
    lights = [_RecordingLight(f"light_{b}", brightness=b) for b in (255, 128, 40)]
    switch = await _setup(hass, *lights)
    ids = [light.entity_id for light in lights]
    await switch.adapt_brightness_switch.async_turn_off()
    for light, brightness in zip(lights, (255, 128, 40), strict=True):
        light.report(brightness=brightness)
    await _settle(hass, switch)

    await _call_light(hass, SERVICE_TURN_OFF, ids)
    await hass.async_block_till_done()
    for light in lights:
        light.commands.clear()
    await _call_light(hass, SERVICE_TURN_ON, ids)
    await _settle(hass, switch)
    for light, brightness in zip(lights, (255, 128, 40), strict=True):
        assert light.commands == [{ATTR_COLOR_TEMP_KELVIN: warm(brightness)}]
        assert light.brightness == brightness

    await _call_light(hass, SERVICE_TURN_OFF, ids)
    await _call_light(hass, SERVICE_TURN_ON, ids, brightness=100)
    await _settle(hass, switch)
    for light in lights:
        assert (light.brightness, light.color_temp_kelvin) == (100, warm(100))


async def test_color_only_profile_corrects_unexpected_brightness(hass):
    """A light can turn on at another brightness than the one we last saw."""
    light = _RecordingLight("light", is_on=False, brightness=50)
    switch = await _setup(hass, light)
    await switch.adapt_brightness_switch.async_turn_off()
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id)
    await _settle(hass, switch)
    assert (light.brightness, light.color_temp_kelvin) == (50, warm(50))


async def test_brightness_step_gives_each_light_its_own_color(hass):
    """Lights in one call end up at different levels, and others are left alone."""
    lights = [_RecordingLight(name) for name in ("one", "two")]
    other = _RecordingLight("other")
    switch = await _setup(hass, *lights)
    await hass.data[LIGHT_COMPONENT].async_add_entities([other])
    await _call_light(hass, SERVICE_TURN_ON, lights[1].entity_id, brightness=150)
    await _settle(hass, switch)
    for light in lights:
        light.commands.clear()

    ids = [light.entity_id for light in (*lights, other)]
    await _call_light(hass, SERVICE_TURN_ON, ids, brightness_step=-55)
    await _settle(hass, switch)
    assert lights[0].commands == [
        {ATTR_BRIGHTNESS: 200, ATTR_COLOR_TEMP_KELVIN: warm(200)},
    ]
    assert lights[1].commands == [
        {ATTR_BRIGHTNESS: 95, ATTR_COLOR_TEMP_KELVIN: warm(95)},
    ]
    assert other.commands == [{ATTR_BRIGHTNESS: 200}]


async def test_step_to_zero_turns_off(hass):
    light = _RecordingLight("light", brightness=20)
    switch = await _setup(hass, light)
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=20)
    await _call_light(
        hass,
        SERVICE_TURN_ON,
        light.entity_id,
        **{ATTR_BRIGHTNESS_STEP: -50},
    )
    await _settle(hass, switch)
    assert not light.is_on


async def test_manual_color_is_kept(hass):
    """Also when one script run, and so one context, dims and then sets a color."""
    light = _RecordingLight("light")
    switch = await _setup(hass, light)
    context = Context()
    for params in ({ATTR_BRIGHTNESS: 100}, {ATTR_COLOR_TEMP_KELVIN: 6000}):
        await hass.services.async_call(
            LIGHT_DOMAIN,
            SERVICE_TURN_ON,
            {ATTR_ENTITY_ID: light.entity_id, **params},
            blocking=True,
            context=context,
        )
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=30)
    light.report(brightness=60)
    await _interval(hass, switch)
    assert light.color_temp_kelvin == 6000
    assert light.commands[-1] == {ATTR_BRIGHTNESS: 30}


@pytest.mark.parametrize(
    "options",
    [
        {CONF_TAKE_OVER_CONTROL_MODE: TakeOverControlMode.PAUSE_ALL.value},
        {CONF_ONLY_ONCE: True},
    ],
    ids=["pause-all", "only-once"],
)
async def test_color_stays_when_adaptation_is_paused(hass, options):
    light = _RecordingLight("light")
    switch = await _setup(hass, light, **options)
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=64)
    await _interval(hass, switch)
    assert light.commands == [{ATTR_BRIGHTNESS: 64}]


async def test_sleep_mode_uses_the_sleep_color(hass):
    light = _RecordingLight("light")
    switch = await _setup(hass, light, sleep_color_temp=2500, sleep_brightness=20)
    await hass.services.async_call(
        SWITCH_DOMAIN,
        SERVICE_TURN_ON,
        {ATTR_ENTITY_ID: switch.sleep_mode_switch.entity_id},
        blocking=True,
    )
    await _settle(hass, switch)
    assert light.color_temp_kelvin == 2500
    light.commands.clear()
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=128)
    await _interval(hass, switch)
    assert light.commands[0] == {ATTR_BRIGHTNESS: 128}
    assert light.color_temp_kelvin == 2500


@pytest.mark.parametrize("detect", [False, True])
async def test_physical_dimmer(hass, detect):
    """The color follows a reported brightness without touching that brightness."""
    light = _RecordingLight("light")
    switch = await _setup(hass, light, **{CONF_DETECT_NON_HA_CHANGES: detect})
    for brightness in (200, 150, 64):  # Holding the button
        light.report(brightness=brightness)
    await _settle(hass, switch)
    assert light.commands == [{ATTR_COLOR_TEMP_KELVIN: warm(64)}]
    assert light.brightness == 64

    await _interval(hass, switch)
    expected = 64 if detect else 255
    assert (light.brightness, light.color_temp_kelvin) == (expected, warm(expected))


async def test_small_reported_change_waits_for_the_interval(hass):
    light = _RecordingLight("light")
    switch = await _setup(hass, light)
    await _interval(hass, switch)
    light.commands.clear()
    light.report(brightness=252)
    await _settle(hass, switch)
    assert light.commands == []


@pytest.mark.parametrize(
    "options",
    [
        {CONF_INTERCEPT: False, CONF_MULTI_LIGHT_INTERCEPT: False},
        {CONF_SEPARATE_TURN_ON_COMMANDS: True},
    ],
    ids=["no-intercept", "separate-commands"],
)
async def test_color_follows_in_second_command(hass, options):
    light = _RecordingLight("light")
    switch = await _setup(hass, light, **options)
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=64)
    await _settle(hass, switch)
    assert light.commands == [
        {ATTR_BRIGHTNESS: 64},
        {ATTR_COLOR_TEMP_KELVIN: warm(64)},
    ]


async def test_turning_off_cancels_the_follow_up(hass):
    light = _RecordingLight("light")
    switch = await _setup(hass, light, **{CONF_SEPARATE_TURN_ON_COMMANDS: True})
    switch._send_split_delay = 60_000
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=64)
    await hass.async_block_till_done()
    assert light.entity_id in switch.manager.dim_to_warm_timers
    await _call_light(hass, SERVICE_TURN_OFF, light.entity_id)
    await hass.async_block_till_done()
    assert not switch.manager.dim_to_warm_timers
    assert not switch.manager.dim_to_warm_requests
    assert not light.is_on


async def test_fade_reports_do_not_restart_the_color(hass, cleanup):
    """Intermediate brightness reports of a requested fade are not new changes."""
    light = _RecordingLight("light")
    switch = await _setup(hass, light)
    await _call_light(
        hass,
        SERVICE_TURN_ON,
        light.entity_id,
        brightness=64,
        transition=0.2,
    )
    assert light.commands == [
        {
            ATTR_BRIGHTNESS: 64,
            ATTR_COLOR_TEMP_KELVIN: warm(64),
            ATTR_TRANSITION: 0.2,
        },
    ]
    assert switch.manager.is_transition_timer_running(light.entity_id)
    for brightness in (200, 120, 64):
        light.report(brightness=brightness)
        await hass.async_block_till_done()
    await _settle(hass, switch)
    assert len(light.commands) == 1


@pytest.mark.parametrize(
    ("mode", "options", "attribute", "to_color"),
    [
        (
            ColorMode.RGB,
            {CONF_PREFER_RGB_COLOR: True},
            ATTR_RGB_COLOR,
            lambda kelvin: tuple(round(c) for c in color_temperature_to_rgb(kelvin)),
        ),
        (
            ColorMode.XY,
            {CONF_USE_XY_FOR_COLOR_TEMP: True},
            ATTR_XY_COLOR,
            color_temperature_to_planckian_xy,
        ),
    ],
)
async def test_color_lights(hass, mode, options, attribute, to_color):
    light = _RecordingLight("light", mode=mode)
    switch = await _setup(hass, light, **options)
    await _call_light(hass, SERVICE_TURN_ON, light.entity_id, brightness=64)
    await _settle(hass, switch)
    assert light.commands == [{ATTR_BRIGHTNESS: 64, attribute: to_color(warm(64))}]
