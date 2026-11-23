"""Bounded, ordered CPU RPC workers started by exec, without training imports."""
import atexit
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import threading


class CPUPreprocessPool:
    def __init__(self, workers):
        if not 1 <= workers <= 8:
            raise ValueError('CPU preprocess workers must be in [1, 8]')
        self.workers = workers
        self.pid = os.getpid()
        self.lock = threading.Lock()
        env = dict(os.environ, USE_TORCH='0', USE_TF='0', USE_FLAX='0',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        self.children = []
        self.executor = ThreadPoolExecutor(max_workers=workers)
        try:
            for _ in range(workers):
                self.children.append(subprocess.Popen(
                    [sys.executable, '-I', str(Path(__file__).with_name('cpu_preprocess_worker.py'))],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env))
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    @staticmethod
    def _call(pair):
        child, tasks = pair
        payload = pickle.dumps(tasks, protocol=5)
        child.stdin.write(struct.pack('!Q', len(payload)))
        child.stdin.write(payload)
        child.stdin.flush()
        def read(n):
            parts = []
            while n:
                b = child.stdout.read(n)
                if not b:
                    raise RuntimeError('CPU preprocessing worker exited unexpectedly')
                parts.append(b)
                n -= len(b)
            return b''.join(parts)
        size = struct.unpack('!Q', read(8))[0]
        ok, result = pickle.loads(read(size))
        if not ok:
            raise RuntimeError('CPU preprocessing worker failed:\n' + result)
        return result

    def map(self, tasks):
        if self.pid != os.getpid():
            raise RuntimeError('Do not reuse a preprocessing pool across fork')
        tasks = list(tasks)
        with self.lock:
            # One bounded request per child. Restore exact source order.
            chunks = [tasks[i::self.workers] for i in range(self.workers)]
            timer = threading.Timer(180, self._terminate)
            timer.daemon = True
            timer.start()
            try:
                results = list(self.executor.map(self._call, zip(self.children, chunks)))
            finally:
                timer.cancel()
            return [results[i % self.workers][i // self.workers] for i in range(len(tasks))]

    def _terminate(self):
        for child in self.children:
            if child.poll() is None:
                child.kill()

    def close(self):
        if self.pid != os.getpid():
            return
        for child in self.children:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        self.executor.shutdown(wait=True)


_pools = {}


def ordered_cpu_map(tasks, workers=2):
    key = (os.getpid(), workers)
    if key not in _pools:
        _pools[key] = CPUPreprocessPool(workers)
    return _pools[key].map(tasks)
