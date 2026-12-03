"""Validate the LIBERO policy and renderer against physical GPU 5, before creating a context."""
import argparse
import ctypes as C
import ctypes.util
import datetime
import json
import os
from pathlib import Path
import subprocess
import uuid

GPU = 5


def cuda_matches(expected):
    driver = C.CDLL("libcuda.so.1")
    count, handle = C.c_int(), C.c_int()
    value = (C.c_ubyte * 16)()
    if driver.cuInit(0) or driver.cuDeviceGetCount(C.byref(count)) or count.value != 1:
        return False
    if driver.cuDeviceGet(C.byref(handle), 0) or driver.cuDeviceGetUuid_v2(C.byref(value), handle):
        return False
    return "GPU-" + str(uuid.UUID(bytes=bytes(value))) == expected


def pci_id(value):
    domain, bus, device = value.lower().split(":")
    slot, function = device.split(".")
    return tuple(int(part, 16) for part in (domain, bus, slot, function))


def egl_matches(expected_uuid, expected_pci):
    egl = C.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.argtypes = [C.c_char_p]
    egl.eglGetProcAddress.restype = C.c_void_p

    def function(name, result, *args):
        address = egl.eglGetProcAddress(name.encode())
        if not address:
            raise RuntimeError(name + " unavailable")
        return C.CFUNCTYPE(result, *args)(address)

    query = function("eglQueryDevicesEXT", C.c_uint, C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_int))
    count = C.c_int()
    if not query(0, None, C.byref(count)) or count.value <= GPU or count.value > 256:
        return {"matched": False, "reason": "EGL index 5 unavailable", "enumerated_count": count.value}
    devices = (C.c_void_p * count.value)()
    if not query(len(devices), devices, C.byref(count)) or count.value <= GPU:
        raise RuntimeError("EGL enumeration changed")
    target = devices[GPU]
    property_string = function("eglQueryDeviceStringEXT", C.c_char_p, C.c_void_p, C.c_int)
    extensions = (property_string(target, 0x3055) or b"").decode().split()
    checks = {}
    if "EGL_EXT_device_persistent_id" in extensions:
        binary = function("eglQueryDeviceBinaryEXT", C.c_uint, C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.POINTER(C.c_int))
        buf, length = (C.c_ubyte * 16)(), C.c_int()
        if binary(target, 0x335C, len(buf), buf, C.byref(length)) and length.value == 16:
            checks["device_uuid"] = "GPU-" + str(uuid.UUID(bytes=bytes(buf))) == expected_uuid
    for extension, attribute in (("EGL_EXT_device_drm_render_node", 0x3377), ("EGL_EXT_device_drm", 0x3233)):
        if extension not in extensions:
            continue
        node = property_string(target, attribute)
        if node:
            sysfs = Path("/sys/class/drm") / Path(os.fsdecode(node)).name / "device"
            if sysfs.exists():
                try:
                    checks[extension] = pci_id(sysfs.resolve().name) == pci_id(expected_pci)
                except ValueError:
                    pass
    return {"matched": bool(checks) and all(checks.values()), "identity_checks": checks, "enumerated_count": count.value}


def configure(mode, require_ready=True):
    if mode not in ("egl", "osmesa"):
        raise ValueError("unknown renderer")
    info = subprocess.check_output(["nvidia-smi", "-i", str(GPU), "--query-gpu=uuid,pci.bus_id",
                                    "--format=csv,noheader"], text=True).strip()
    identity, pci = [x.strip() for x in info.split(",")]
    if not identity.startswith("GPU-"):
        raise RuntimeError("GPU 5 UUID unavailable")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU) if mode == "egl" else identity
    os.environ["MUJOCO_GL"] = mode
    os.environ["PYOPENGL_PLATFORM"] = mode
    if mode == "egl":
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(GPU)
    else:
        os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
        os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    cuda_ok = cuda_matches(identity)
    if not cuda_ok and require_ready:
        raise RuntimeError("CUDA visible device does not match physical GPU 5")
    result = {"physical_gpu": GPU, "renderer": mode, "cuda_uuid_matches": cuda_ok}
    if mode == "egl":
        try:
            result["egl"] = egl_matches(identity, pci)
        except (OSError, RuntimeError) as error:
            result["egl"] = {"matched": False, "reason": str(error)}
        render_ok = result["egl"]["matched"]
    else:
        render_ok = False
        for library in (ctypes.util.find_library("OSMesa"), "libOSMesa.so.8"):
            if library:
                try:
                    C.CDLL(library)
                    render_ok = True
                    break
                except OSError:
                    continue
        result["osmesa_library_loadable"] = render_ok
    result["ready_for_context_test"] = cuda_ok and render_ok
    result["utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if require_ready and not result["ready_for_context_test"]:
        raise RuntimeError("renderer device or software backend not verified: " + json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", choices=("egl", "osmesa"), required=True)
    print(json.dumps(configure(parser.parse_args().renderer, require_ready=False)))
