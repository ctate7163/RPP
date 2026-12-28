"""rover_photogrammetry.ibr.sky_labels: a label painted on the horizon strip reaches the disc's texel and the frame's pixel of its direction."""
import numpy as np

from rover_photogrammetry.ibr import shell, sky_labels as sl


def _frame(S=2048):
    table = np.radians(90.0 + 20.0 + 5.0 * np.sin(np.linspace(0, 2 * np.pi, 360, endpoint=False)))
    return {"size": S, "rpx": S / 2.0 - 6, "fr": 0.97, "table": table}


def test_strip_shape_and_rows():
    assert sl.strip_shape(8192) == (865, 8192) or sl.strip_shape(8192) == (864, 8192)
    r0, r1 = sl.strip_rows(4096)
    assert abs((90.0 - r0 / 4096 * 180.0) - 30.0) < 0.05 and abs((90.0 - r1 / 4096 * 180.0) + 8.0) < 0.05


def test_disc_texel_reads_its_direction():
    fr = _frame()
    el, az = np.array([-5.0, 0.0, 12.0, 14.0]), np.array([10.0, 123.0, 250.0, 359.0])
    uv = shell.disc_uv(shell._dirs(el, az), fr["size"], fr["rpx"], fr["fr"], fr["table"])
    E, A, inside = sl.disc_directions(fr)
    r, c = (uv[:, 1] * fr["size"]).astype(int), (uv[:, 0] * fr["size"]).astype(int)
    assert inside[r, c].all()
    assert np.abs(E[r, c] - el).max() < 0.1 and np.abs((A[r, c] - az + 180) % 360 - 180).max() < 0.1
    rows, W = sl.strip_shape(4096)
    strip = np.zeros((rows, W), np.uint8)
    strip[:, : W // 2] = sl.SKY                                # the eastern half sky, the western terrain
    strip[:, W // 2:] = sl.TERRAIN
    on = sl.labels_on_disc(strip, fr)
    assert list(on[r, c]) == [sl.SKY, sl.SKY, sl.TERRAIN, sl.TERRAIN]
    assert on[fr["size"] // 2, fr["size"] // 2] == 0           # straight down: outside the strip


class _Pinhole:
    width, height, f = 640, 480, 500.0

    def cam_from_img(self, xy):
        return (np.asarray(xy, float) - (self.width / 2.0, self.height / 2.0)) / self.f


def test_frame_pixel_reads_the_label_of_what_it_shows():
    cam, pivot = _Pinhole(), np.array([3.0, -2.0, 1.0])
    east, north, up = np.eye(3)
    R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])     # looks north, x east, y down
    C = pivot + np.array([0.25, 0.0, 0.0])                     # a quarter meter east of the pivot
    rng = np.full((512, 1024), 20.0, np.float32)               # a sphere of 20 m about the pivot
    el, az = 4.0, 3.0
    d = np.array([np.cos(np.radians(el)) * np.sin(np.radians(az)), np.cos(np.radians(el)) * np.cos(np.radians(az)), np.sin(np.radians(el))])
    Xc = R @ (pivot + 20.0 * d - C)
    px = Xc[:2] / Xc[2] * cam.f + (cam.width / 2.0, cam.height / 2.0)
    E, A = sl.frame_directions(cam, R, C, pivot, east, north, up, rng)
    r, c = int(px[1]), int(px[0])
    assert abs(E[r, c] - el) < 0.1 and abs(A[r, c] - az) < 0.1
    E0, A0 = sl.frame_directions(cam, R, C, pivot, east, north, up, None)      # without the depth: the parallax is left in
    assert abs(A0[r, c] - az) > 0.5
    rows, W = sl.strip_shape(4096)
    strip = np.full((rows, W), sl.TERRAIN, np.uint8)
    strip[: int((30.0 - el) / 38.0 * rows)] = sl.SKY           # sky above 4 deg
    lab = sl.labels_in_frame(strip, cam, R, C, pivot, east, north, up, rng)
    assert lab[r - 8, c] == sl.SKY and lab[r + 8, c] == sl.TERRAIN


def test_read_paint(tmp_path):
    import cv2
    a = np.full((10, 30, 3), 90, np.uint8)
    a[:, :10] = sl.PAINT_BGR[sl.SKY]; a[:, 10:20] = sl.PAINT_BGR[sl.TERRAIN]
    cv2.imwrite(str(tmp_path / "p.png"), a)
    y = sl.read_paint(tmp_path / "p.png")
    assert (y[:, :10] == sl.SKY).all() and (y[:, 10:20] == sl.TERRAIN).all() and (y[:, 20:] == 0).all()
