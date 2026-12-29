import argparse
import json
import sys
from .core import registry, verify_checkpoint

def main(argv=None):
    p = argparse.ArgumentParser(description="CausalMark-Net research inference")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="list the nine frozen model identifiers")
    v = sub.add_parser("verify-checkpoint")
    v.add_argument("--model-id", required=True, choices=registry())
    v.add_argument("--checkpoint", required=True)
    q = sub.add_parser("infer", help="infer on a preprocessed 256x256 face crop")
    q.add_argument("--model-id", required=True, choices=registry())
    q.add_argument("--checkpoint", required=True)
    q.add_argument("--image", required=True)
    q.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = p.parse_args(argv)
    try:
        if args.command == "models":
            print(json.dumps(registry(), indent=2))
        elif args.command == "verify-checkpoint":
            spec = verify_checkpoint(args.model_id, args.checkpoint)
            print(json.dumps({"status":"PASS", "checkpoint_sha256":spec["checkpoint_sha256"]},indent=2))
        else:
            from .inference import load_model, predict
            model = load_model(args.model_id, args.checkpoint, args.device)
            print(json.dumps({"model_id":args.model_id,**predict(model,args.image,args.device)},indent=2))
        return 0
    except (OSError, ValueError, ImportError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
