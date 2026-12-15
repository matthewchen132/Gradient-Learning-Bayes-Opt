"""Closed-loop runs of the rule of the earlier draft (eqs. 13-19), same seeds and settings as batch.py.
usage: python3 batch_orig.py rkhs|sdf   ->  results_orig_<barrier>.pkl"""
import pickle, time, sys
from multiprocessing import Pool
from batch import job

if __name__ == '__main__':
    barrier = sys.argv[1]; ex = dict(barrier=barrier)
    methods = ['orig', 'orig_cand']
    jobs = [(m, s, 2, False, ex) for s in range(20) for m in methods]
    if barrier == 'rkhs':
        jobs += [(m, s, M, False, ex) for M in (1, 4) for s in range(10) for m in methods]
    t0 = time.time(); res = []
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            res.append(r)
            if i % 10 == 0: print("%d/%d done, %.0fs" % (i + 1, len(jobs), time.time() - t0), flush=True)
    pickle.dump(res, open('results_orig_%s.pkl' % barrier, 'wb'))
    print("all done in %.0fs" % (time.time() - t0), flush=True)
