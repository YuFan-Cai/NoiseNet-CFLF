"""Train/resume/export the independent P4-conditioned cWGAN-GP adaptation."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from noisenet_revision.cwgan_lpd_training import CWGANTrainConfig, train, export_checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    t=sub.add_parser('train');t.add_argument('--config',required=True);t.add_argument('--output',required=True)
    t.add_argument('--stop-after',type=int)
    r=sub.add_parser('resume');r.add_argument('--output',required=True);r.add_argument('--stop-after',type=int)
    e=sub.add_parser('export');e.add_argument('--checkpoint',required=True);e.add_argument('--output',required=True)
    e.add_argument('--count',type=int,default=1000);e.add_argument('--seed',type=int,default=370041)
    e.add_argument('--batch-size',type=int,default=8);e.add_argument('--device',default='cpu')
    args=p.parse_args()
    if args.action=='export':
        result=export_checkpoint(args.checkpoint,args.output,count=args.count,seed=args.seed,
                                 batch_size=args.batch_size,device=args.device)
    else:
        path=args.config if args.action=='train' else Path(args.output)/'config.json'
        result=train(CWGANTrainConfig.load(path),args.output,resume=args.action=='resume',stop_after=args.stop_after)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
