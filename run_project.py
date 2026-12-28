"""Rebuild data, verify sources, train all candidates, evaluate and create reports."""
import sys,os,argparse
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2');os.environ.setdefault('TF_NUM_INTRAOP_THREADS','6');os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from prepare import prepare
from verify_sources import verify
from model import train
from visualize import main as charts
from summarize import main as summarize
from predict import replay
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--cnn-epochs',type=int,default=12);a.add_argument('--head-epochs',type=int,default=6);a.add_argument('--fine-epochs',type=int,default=8);p=a.parse_args()
    if min(p.cnn_epochs,p.head_epochs,p.fine_epochs)<1:a.error('Epoch counts must be positive')
    prepare();print(verify());train(cnn_epochs=p.cnn_epochs,head_epochs=p.head_epochs,fine_epochs=p.fine_epochs);charts();summarize();print(replay())
