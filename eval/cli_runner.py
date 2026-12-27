import runpy
import sys

BANNED = {"cv2", "skimage", "imageio", "matplotlib", "torch", "tensorflow", "jax"}


class _Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BANNED:
            raise ImportError(f"module {name!r} is not allowed in this task")
        return None


sys.meta_path.insert(0, _Blocker())
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
