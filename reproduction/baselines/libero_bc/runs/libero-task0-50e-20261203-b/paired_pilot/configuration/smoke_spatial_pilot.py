"""Check paired-prefix identity, calibration and view perturbation before repeating the pilot."""
import os
from pathlib import Path
import sys
import numpy as np


def main():
    env, run=map(Path,sys.argv[1:3])
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    os.environ["LIBERO_CONFIG_PATH"]=str(env/"runs/libero_bc/accept-after-instance-change/libero_config")
    sys.path.insert(0,str(env/"repos/libero_verified"))
    import torch
    from libero.libero.benchmark import get_benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from libero.lifelong.utils import control_seed
    from spatial_geometry import calibration, render
    from spatial_pilot import prefix, read, task_files
    dest=run/"probe-smoke"; dest.mkdir(exist_ok=True)
    plan=read(env/"records/baselines/libero_bc/smoke_config.json")
    src=env/"repos/libero_verified"
    files,_=task_files(src,plan,dest)
    task=get_benchmark("LIBERO_SPATIAL")(0).get_task(0)
    states=torch.load(src/"libero/libero/init_files"/task.problem_folder/task.init_states_file,weights_only=False,map_location="cpu")
    for goal in ("A","B"):
        control_seed(100)
        sim=OffScreenRenderEnv(bddl_file_name=str(files[goal]),camera_heights=128,camera_widths=128,camera_depths=True)
        try:
            obs,hashes,banks,errors=prefix(sim,states[0],100,goal=="A")
            if goal=="A":
                expected=hashes
                for bank in banks.values():
                    for params in calibration(sim.sim).values():
                        pixels,cov=render(bank,*params)
                        assert pixels.shape==(128,128,3) and 0<cov<=1
                cam=sim.sim.model.camera_name2id("agentview")
                parent=sim.sim.model.cam_bodyid[cam]
                rotation=sim.sim.data.body_xmat[parent].reshape(3,3)
                old=sim.sim.data.cam_xpos[cam].copy()
                sim.sim.model.cam_pos[cam]+=rotation.T@np.array([.03,0,0])
                sim.sim.forward()
                assert np.allclose(sim.sim.data.cam_xpos[cam]-old,[.03,0,0])
                shifted=sim.env._get_observations(force_update=True)
                assert not np.array_equal(obs["agentview_image"],shifted["agentview_image"])
                print("Maximum projection round-trip error (pixels)",max(errors))
            else:
                assert expected==hashes
            assert not any(sim.env._eval_predicate(["on","akita_black_bowl_"+str(i),"plate_1"]) for i in (1,2))
        finally:
            sim.close()
    print("PASS: paired state/RGB-D hashes, nine bank layouts, original and shifted cameras")


if __name__=="__main__":
    main()
