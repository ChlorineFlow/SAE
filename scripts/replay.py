"""Run python replay.py synthetic_live_PT2401.csv 1 to print one reading per second."""
import sys,time,csv,json
from collections import deque
def readings(path,delay=1):
    history=deque(maxlen=72)
    with open(path,newline='') as f:
        for row in csv.DictReader(f):
            pid=row.pop('patient_id')
            minute=int(row.pop('minutes_since_sepsis'))
            history.append([float(v) for v in row.values()])
            yield pid,minute,list(history)
            time.sleep(delay)
if __name__=='__main__':
    for pid,t,X in readings(sys.argv[1],float(sys.argv[2]) if len(sys.argv)>2 else 1):
        print(json.dumps(dict(patient_id=pid,minute=t,ready=len(X)==72,features=X[-1])),flush=True)
