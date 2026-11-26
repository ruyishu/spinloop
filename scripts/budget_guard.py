"""Restart the serial queue after controller failures, within its single-H20 lease."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from budget_queue import END, RESERVE, RUN, SCRIPTS


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    guard=(RUN/"guard.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    last_restart=0
    while time.time()<END-RESERVE:
        with (RUN/"queue.lock").open("a") as test:
            try:
                fcntl.flock(test,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                live=True
            else:
                live=False
        if not live and time.time()-last_restart>45 and END-time.time()>30:
            with (RUN/"controller.log").open("a") as log:
                child=subprocess.Popen([sys.executable,"-u",str(SCRIPTS/"budget_queue.py")],
                                       cwd=SCRIPTS.parent,env=dict(os.environ,CUDA_VISIBLE_DEVICES="0"),
                                       stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                       start_new_session=True)
            (RUN/"controller.pid").write_text(str(child.pid)+"\n")
            last_restart=time.time()
            print("Resumed queue",child.pid,flush=True)
        time.sleep(min(20,max(0,END-RESERVE-time.time())))


if __name__=="__main__":
    main()
