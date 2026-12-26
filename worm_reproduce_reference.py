import argparse
import math
import os
from pathlib import Path

import genesis as gs
import torch

from worm_env import WormEnv


def resolve_mesh_path(mesh_path: str | None) -> str | None:
    if mesh_path is not None:
        return mesh_path
    candidates = [
        "meshes/worm/worm.obj",
        "genesis/assets/meshes/worm/worm.obj",
        os.path.join(os.path.dirname(__file__), "meshes/worm/worm.obj"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def tensor_to_list(x: torch.Tensor):
    return [float(v) for v in x.detach().cpu().tolist()]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the exact open-loop actuation used in worm.py inside the WormEnv scene."
        )
    )
    parser.add_argument("--mesh_path", type=str, default=None)
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--material_E", type=float, default=5e5)
    parser.add_argument("--material_nu", type=float, default=0.45)
    parser.add_argument(
        "--material_rho",
        type=float,
        default=10000.0,
        help="worm.py uses rho=10000. Use this if you want the same material density.",
    )
    parser.add_argument(
        "--signal_scale",
        type=float,
        default=1.0,
        help="Scale in actu=(0,0,0, signal_scale*(offset + sin(...))). worm.py uses 1.0.",
    )
    parser.add_argument(
        "--signal_offset",
        type=float,
        default=0.5,
        help="worm.py uses 0.5 in 0.5 + sin(...).",
    )
    parser.add_argument(
        "--signal_freq_coeff",
        type=float,
        default=0.005,
        help="worm.py uses sin(0.005 * pi * i).",
    )
    parser.add_argument(
        "--record_video",
        action="store_true",
        help="Record a video with the same camera configuration used in worm.py.",
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default="worm_reference_reproduction.mp4",
    )
    parser.add_argument(
        "--print_every",
        type=int,
        default=0,
        help="If > 0, print actuation every N steps.",
    )
    args = parser.parse_args()

    gs.init(backend=gs.cuda, precision="32", logging_level="warning")

    env = WormEnv(
        num_envs=1,
        show_viewer=False,
        mesh_path=resolve_mesh_path(args.mesh_path),
        add_camera_for_recording=args.record_video,
        reward_mode="tip_signed",
        material_E=args.material_E,
        material_nu=args.material_nu,
        material_rho=args.material_rho,
        episode_length_steps=args.horizon,
        clamp_actuation=False,
        w_terminal_progress=0.0,
    )

    env.reset()

    if args.record_video and env.record_cam is not None:
        env.record_cam.start_recording()

    state0 = env.worm.get_state()
    pos0 = state0.pos[0] if state0.pos.dim() == 3 else state0.pos
    com0 = pos0.mean(dim=0)
    tip_y0 = pos0[:, 1].min()

    history = []
    for i in range(args.horizon):
        a3 = args.signal_scale * (args.signal_offset + math.sin(args.signal_freq_coeff * math.pi * i))
        actu = (0.0, 0.0, 0.0, a3)
        env.worm.set_actuation(actu)
        env.scene.step()

        if args.record_video and env.record_cam is not None:
            env.record_cam.render()

        if args.print_every > 0 and (i % args.print_every == 0):
            print(f"step={i:4d} actuation={actu}")

        state_i = env.worm.get_state()
        pos_i = state_i.pos[0] if state_i.pos.dim() == 3 else state_i.pos
        com_i = pos_i.mean(dim=0)
        tip_y_i = pos_i[:, 1].min()
        history.append((i, float(a3), float(com_i[1]), float(tip_y_i)))

    state1 = env.worm.get_state()
    pos1 = state1.pos[0] if state1.pos.dim() == 3 else state1.pos
    com1 = pos1.mean(dim=0)
    tip_y1 = pos1[:, 1].min()

    delta_com = com1 - com0
    delta_tip_y = tip_y1 - tip_y0
    signed_tip_forward = -(delta_tip_y.item())
    signed_com_forward = -(delta_com[1].item())

    print("\n=== Reference reproduction summary ===")
    print(f"mesh_path: {resolve_mesh_path(args.mesh_path)}")
    print(f"horizon: {args.horizon}")
    print(f"material: E={args.material_E}, nu={args.material_nu}, rho={args.material_rho}")
    print(
        "signal: a3 = "
        f"{args.signal_scale} * ({args.signal_offset} + sin({args.signal_freq_coeff} * pi * i))"
    )
    print(f"initial COM: {tensor_to_list(com0)}")
    print(f"final   COM: {tensor_to_list(com1)}")
    print(f"delta   COM: {tensor_to_list(delta_com)}")
    print(f"initial tip_y: {float(tip_y0):.12f}")
    print(f"final   tip_y: {float(tip_y1):.12f}")
    print(f"delta   tip_y: {float(delta_tip_y):.12f}")
    print(f"signed forward COM progress (-delta_y): {signed_com_forward:.12f}")
    print(f"signed forward tip progress (-delta_tip_y): {signed_tip_forward:.12f}")

    if args.record_video and env.record_cam is not None:
        video_path = str(Path(args.video_path).resolve())
        env.record_cam.stop_recording(video_path, fps=60)
        print(f"video saved to: {video_path}")


if __name__ == "__main__":
    main()
