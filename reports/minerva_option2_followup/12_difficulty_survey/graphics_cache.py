"""Keep static GPU resources for identical compiled XML during repeated hard resets."""
import hashlib
import mujoco
import robosuite.environments.base as base
from robosuite.utils.binding_utils import MjSim


def enable():
    # Call after enabling the verified compiled-model loader.
    assert getattr(MjSim, "_drawer_mjb", False)
    if getattr(MjSim, "_drawer_graphics", False):
        return
    loader = MjSim.from_xml_string.__func__
    original_free = MjSim.free
    original_context = base.MjRenderContextOffscreen
    held = {}

    def load(cls, xml):
        sim = loader(cls, xml)
        sim._drawer_xml = hashlib.sha256(xml.encode("utf8")).hexdigest()
        return sim

    def free(sim):
        ctx = sim._render_context_offscreen
        if ctx is not None and hasattr(sim, "_drawer_xml"):
            held.clear()
            held[sim._drawer_xml] = ctx
            sim._render_context_offscreen = None
            ctx.sim = ctx.model = ctx.data = None
        original_free(sim)

    def context(sim, device_id, max_width=640, max_height=480):
        ctx = held.pop(getattr(sim, "_drawer_xml", None), None)
        if ctx is None or ctx.device_id != device_id:
            return original_context(sim, device_id, max_width=max_width, max_height=max_height)
        # Keep the immutable compiled meshes/textures, the GL context and its
        # drawing buffers. Rebuild all per-scene camera, selection and draw state.
        ctx.gl_ctx.make_current()
        sim.forward()
        sim.add_render_context(ctx)
        ctx.sim, ctx.model, ctx.data = sim, sim.model, sim.data
        ctx.scn = mujoco.MjvScene(sim.model._model, maxgeom=1000)
        ctx.cam = mujoco.MjvCamera()
        ctx.cam.fixedcamid = 0
        ctx.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        ctx.vopt = mujoco.MjvOption()
        ctx.pert = mujoco.MjvPerturb()
        ctx.pert.active = ctx.pert.select = 0
        ctx.pert.skinselect = -1
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctx.con)
        return ctx

    MjSim.from_xml_string = classmethod(load)
    MjSim.free = free
    base.MjRenderContextOffscreen = context
    MjSim._drawer_graphics = True
