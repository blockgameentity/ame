//! The real moon: where it stands in the sky right now and how much of it is
//! lit, from the Astronomical Almanac's low-precision formulas (about 0.3°,
//! plenty for a wallpaper), then fitted into the panorama: it rises at the
//! left end of the desk, crosses the monitors and sets at the right end
//! (facing the equator, east is on the left), its height in the sky scaled
//! into the visible strip above the horizon.
//!
//! The location comes from the config, or else from the system time zone:
//! tzdata lists the coordinates of each zone's principal city, which is near
//! enough for the moon and keeps any real address out of the config.

use std::f64::consts::{PI, TAU};

/// The moon as seen from the ground. Angles in radians.
#[derive(Clone, Copy, Debug)]
pub struct Moon {
    /// Altitude above the horizon (topocentric) and azimuth from north,
    /// clockwise (east = +90°).
    pub alt: f64,
    pub az: f64,
    /// Fraction of the disc lit, 0 (new) .. 1 (full).
    pub lit: f64,
    /// Direction of the lit side on the sky: angle from "right" toward "up",
    /// as someone looking at the moon sees it.
    pub limb: f64,
}

type V3 = [f64; 3];
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: V3) -> V3 {
    let l = dot(a, a).sqrt().max(1e-12);
    scale(a, 1.0 / l)
}

/// The moon at unix time `t` (s) from latitude/longitude `lat`, `lon` (degrees).
pub fn moon(t: f64, lat: f64, lon: f64) -> Moon {
    let n = t / 86400.0 + 2440587.5 - 2451545.0; // days since J2000
    let tc = n / 36525.0;
    let r = f64::to_radians;
    let s = |a: f64, b: f64| r(a + b * tc).sin();
    let c = |a: f64, b: f64| r(a + b * tc).cos();
    // Moon: ecliptic longitude, latitude, horizontal parallax.
    let lam = r(218.32 + 481267.881 * tc + 6.29 * s(134.9, 477198.85) - 1.27 * s(259.2, -413335.38)
        + 0.66 * s(235.7, 890534.23)
        + 0.21 * s(269.9, 954397.70)
        - 0.19 * s(357.5, 35999.05)
        - 0.11 * s(186.6, 966404.05));
    let bet = r(5.13 * s(93.3, 483202.03) + 0.28 * s(228.2, 960400.87) - 0.28 * s(318.3, 6003.18)
        - 0.17 * s(217.6, -407332.20));
    let par = r(0.9508 + 0.0518 * c(134.9, 477198.85) + 0.0095 * c(259.2, -413335.38)
        + 0.0078 * c(235.7, 890534.23)
        + 0.0028 * c(269.9, 954397.70));
    // Sun: ecliptic longitude.
    let lsun = sun_longitude(n);
    let enu = |lam: f64, bet: f64| enu(n, lat, lon, lam, bet);
    let m = enu(lam, bet);
    let sun = enu(lsun, 0.0);
    let alt0 = m[2].clamp(-1.0, 1.0).asin();
    // Seen from the ground rather than the earth's centre: about a degree lower.
    let alt = alt0 - par * alt0.cos();
    let az = m[0].atan2(m[1]).rem_euclid(TAU);
    let ce = dot(m, sun).clamp(-1.0, 1.0);
    // Bright limb: the sun's direction across the sky at the moon, measured
    // against the local vertical through the moon.
    let toward = sub(sun, scale(m, ce));
    let up = norm(sub([0.0, 0.0, 1.0], scale(m, m[2])));
    let right = cross(m, up);
    Moon { alt, az, lit: (1.0 - ce) / 2.0, limb: dot(toward, up).atan2(dot(toward, right)) }
}

/// The sun at unix time `t` from `lat`, `lon` (degrees): altitude and
/// azimuth as for the moon (lit 1, limb 0: it is drawn as a full disc).
pub fn sun(t: f64, lat: f64, lon: f64) -> Moon {
    let n = t / 86400.0 + 2440587.5 - 2451545.0;
    let s = enu(n, lat, lon, sun_longitude(n), 0.0);
    Moon { alt: s[2].clamp(-1.0, 1.0).asin(), az: s[0].atan2(s[1]).rem_euclid(TAU), lit: 1.0, limb: 0.0 }
}

/// The sun's ecliptic longitude, `n` days after J2000 (radians).
fn sun_longitude(n: f64) -> f64 {
    let g = (357.528 + 0.9856003 * n).to_radians();
    (280.460 + 0.9856474 * n + 1.915 * g.sin() + 0.020 * (2.0 * g).sin()).to_radians()
}

/// Ecliptic longitude and latitude, `n` days after J2000, as a unit vector
/// in local east, north, up at `lat`, `lon` (degrees).
fn enu(n: f64, lat: f64, lon: f64, lam: f64, bet: f64) -> V3 {
    let eps = (23.439 - 0.0000004 * n).to_radians();
    let lst = (280.46061837 + 360.98564736629 * n + lon).to_radians();
    let phi = lat.to_radians();
    let x = bet.cos() * lam.cos();
    let y = bet.cos() * lam.sin() * eps.cos() - bet.sin() * eps.sin();
    let z = bet.cos() * lam.sin() * eps.sin() + bet.sin() * eps.cos();
    let (ra, dec) = (y.atan2(x), z.clamp(-1.0, 1.0).asin());
    let h = lst - ra;
    [
        -dec.cos() * h.sin(),
        dec.sin() * phi.cos() - dec.cos() * h.cos() * phi.sin(),
        dec.sin() * phi.sin() + dec.cos() * h.cos() * phi.cos(),
    ]
}

/// Where the moon goes in the panorama: (yaw, v = tan elevation), radians.
/// `left`, `right`: yaw of the desk's two ends; `v_top`: the top of the
/// visible sky; `radius`: the drawn moon's angular radius.
pub fn place(m: &Moon, lat: f64, left: f64, right: f64, v_top: f64, radius: f64) -> (f64, f64) {
    // Face the equator: south in the north, north in the south. East then
    // falls on the left either way.
    let facing = if lat >= 0.0 { PI } else { 0.0 };
    let rel = (m.az - facing + PI).rem_euclid(TAU) - PI;
    let margin = 1.6 * radius;
    let (lo, hi) = (left + margin, right - margin);
    // Rising (rel about -90° and earlier) maps onto the left end, setting
    // onto the right end; 135° either side covers moonrise and moonset.
    let u = (rel / (0.75 * PI)).clamp(-1.0, 1.0);
    let yaw = if u < 0.0 { -u * lo } else { u * hi };
    // Height: real altitude scaled into the strip above the horizon; below
    // the horizon it keeps sinking (the sea covers it).
    let v = v_max(v_top, radius) * (m.alt / 70f64.to_radians()).min(1.0);
    (yaw, v)
}

/// The height (tan elevation) that `place` gives an altitude of 70° and up.
pub fn v_max(v_top: f64, radius: f64) -> f64 {
    (v_top - 1.6 * radius).max(2.0 * radius)
}

/// The stretch of time around `t` in which the moon is lower than `alt`
/// (radians): (start, end), unix s, each to about 10 s. Where it stays down
/// for days (near the poles) the ends are cut off at about a day and a half.
pub fn below_span(t: f64, lat: f64, lon: f64, alt: f64) -> (f64, f64) {
    const STEP: f64 = 600.0;
    const LIMIT: f64 = 36.0 * 3600.0;
    let low = |t: f64| moon(t, lat, lon).alt < alt;
    let edge = |dir: f64| -> f64 {
        let mut a = t;
        while (a - t).abs() < LIMIT {
            let b = a + dir * STEP;
            if !low(b) {
                // The crossing is between a (low) and b (not): bisect.
                let (mut lo, mut hi) = (a, b);
                while (hi - lo).abs() > 10.0 {
                    let m = 0.5 * (lo + hi);
                    if low(m) { lo = m } else { hi = m }
                }
                return 0.5 * (lo + hi);
            }
            a = b;
        }
        a
    };
    (edge(-1.0), edge(1.0))
}

/// Latitude and longitude (degrees) of the system time zone's principal
/// city, from tzdata (zone.tab, then zone1970.tab).
pub fn zone_location() -> Option<(f64, f64)> {
    let target = std::fs::read_link("/etc/localtime").ok()?;
    let target = std::fs::canonicalize("/etc/localtime").ok().unwrap_or(target);
    let s = target.to_string_lossy().into_owned();
    let i = s.find("zoneinfo/")?;
    let (dir, zone) = (&s[..i + 8], &s[i + 9..]);
    let zone = std::env::var("TZ").ok().filter(|z| !z.is_empty() && !z.starts_with(':')).unwrap_or(zone.to_string());
    for tab in ["zone.tab", "zone1970.tab"] {
        let Ok(text) = std::fs::read_to_string(format!("{dir}/{tab}")) else { continue };
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() >= 3 && f[2] == zone {
                return parse_iso6709(f[1]);
            }
        }
    }
    None
}

/// "+5540+01235" or "+554000+0123500" -> (55.67, 12.58).
fn parse_iso6709(s: &str) -> Option<(f64, f64)> {
    let split = s[1..].find(['+', '-'])? + 1;
    let part = |p: &str, deg_digits: usize| -> Option<f64> {
        let sign = if p.starts_with('-') { -1.0 } else { 1.0 };
        let d = &p[1..];
        let deg: f64 = d.get(..deg_digits)?.parse().ok()?;
        let min: f64 = d.get(deg_digits..deg_digits + 2)?.parse().ok()?;
        let sec: f64 = d.get(deg_digits + 2..deg_digits + 4).and_then(|x| x.parse().ok()).unwrap_or(0.0);
        Some(sign * (deg + min / 60.0 + sec / 3600.0))
    };
    Some((part(&s[..split], 2)?, part(&s[split..], 3)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Unix times of known lunar phases (UTC).
    const FULL_2025_01_13: f64 = 1736807220.0; // 22:27
    const NEW_2025_01_29: f64 = 1738154160.0; // 12:36
    const FIRST_Q_2025_01_06: f64 = 1736191560.0; // 23:56

    #[test]
    fn phases_match_the_almanac() {
        assert!(moon(FULL_2025_01_13, 55.7, 12.6).lit > 0.99);
        assert!(moon(NEW_2025_01_29, 55.7, 12.6).lit < 0.01);
        let q = moon(FIRST_Q_2025_01_06, 55.7, 12.6).lit;
        assert!((q - 0.5).abs() < 0.03, "first quarter lit {q}");
    }

    #[test]
    fn it_rises_and_sets_every_day() {
        // Over one day from mid-latitudes the moon crosses the horizon.
        let alts: Vec<f64> = (0..96).map(|k| moon(FULL_2025_01_13 + k as f64 * 900.0, 55.7, 12.6).alt).collect();
        let crossings = alts.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
        assert!((1..=3).contains(&crossings), "{crossings} horizon crossings");
        // A full moon is opposite the sun: highest around local midnight.
        let (k, _) = alts.iter().enumerate().fold((0, -9.0), |b, (k, &a)| if a > b.1 { (k, a) } else { b });
        let hour = (22.45 + k as f64 * 0.25) % 24.0; // UTC
        assert!((22.0..=24.0).contains(&hour) || hour < 1.5, "culminates at {hour} UTC");
    }

    #[test]
    fn a_waxing_moon_is_lit_on_the_right_in_the_north() {
        // Evening after first quarter, seen from the north: lit side faces
        // the setting sun, to the right (west) of the moon.
        let m = moon(FIRST_Q_2025_01_06 - 4.0 * 3600.0, 55.7, 12.6);
        assert!(m.limb.cos() > 0.3, "limb angle {}", m.limb.to_degrees());
    }

    #[test]
    fn rise_on_the_left_set_on_the_right() {
        let rising = Moon { alt: 0.0, az: 90f64.to_radians(), lit: 1.0, limb: 0.0 };
        let setting = Moon { alt: 0.0, az: 270f64.to_radians(), lit: 1.0, limb: 0.0 };
        let (a, _) = place(&rising, 55.0, -1.4, 1.1, 0.3, 0.045);
        let (b, _) = place(&setting, 55.0, -1.4, 1.1, 0.3, 0.045);
        assert!(a < -0.5 && b > 0.5, "{a} {b}");
        let south = Moon { alt: 0.3, az: PI, lit: 1.0, limb: 0.0 };
        assert!(place(&south, 55.0, -1.4, 1.1, 0.3, 0.045).0.abs() < 1e-9);
    }

    #[test]
    fn the_span_below_brackets_the_moon_being_down() {
        // 2026-12-14 07:44 CET from Copenhagen: a waxing crescent, down since
        // the evening before and rising before noon.
        let t = 1797230640.0;
        let (lat, lon) = (55.7, 12.6);
        assert!(moon(t, lat, lon).alt < 0.0);
        let (a, b) = below_span(t, lat, lon, 0.0);
        assert!(a < t && t < b);
        assert!((b - a) > 10.0 * 3600.0 && (b - a) < 20.0 * 3600.0, "{} h", (b - a) / 3600.0);
        // The ends are the horizon crossings.
        assert!(moon(a - 60.0, lat, lon).alt > 0.0 && moon(a + 60.0, lat, lon).alt < 0.0);
        assert!(moon(b - 60.0, lat, lon).alt < 0.0 && moon(b + 60.0, lat, lon).alt > 0.0);
    }

    #[test]
    fn the_winter_sun_over_copenhagen() {
        // 2026-12-14 from 55.7 N, 12.6 E: sunrise 08:37 and sunset 15:38 CET
        // (the centre crosses the true horizon a little later and earlier),
        // highest (about 11°) near 12:08, in the south.
        let day = 1797206400.0; // 00:00 UTC
        let at = |h: f64| sun(day + h * 3600.0, 55.7, 12.6);
        assert!(at(8.0).alt > 0.0 && at(8.0).alt < 0.07, "{}", at(8.0).alt.to_degrees()); // 09:00 CET
        assert!(at(7.0).alt < 0.0);
        assert!(at(14.75).alt < 0.0); // 15:45 CET
        let noon = at(11.13);
        assert!((noon.alt.to_degrees() - 10.9).abs() < 0.5, "{}", noon.alt.to_degrees());
        assert!((noon.az.to_degrees() - 180.0).abs() < 3.0, "{}", noon.az.to_degrees());
    }

    #[test]
    fn coordinates_parse() {
        let (la, lo) = parse_iso6709("+5540+01235").unwrap();
        assert!((la - 55.667).abs() < 0.01 && (lo - 12.583).abs() < 0.01);
        let (la, lo) = parse_iso6709("-3352+15113").unwrap();
        assert!((la + 33.867).abs() < 0.01 && (lo - 151.217).abs() < 0.01);
        let (la, _) = parse_iso6709("+404251-0740023").unwrap();
        assert!((la - 40.714).abs() < 0.01);
    }
}
