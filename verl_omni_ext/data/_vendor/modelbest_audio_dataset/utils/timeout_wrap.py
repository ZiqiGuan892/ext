from __future__ import annotations
import threading
import functools


def timeout(seconds):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            result = [None]
            exception = [None]

            def worker():
                try:
                    result[0] = func(*args, **kwargs)
                except Exception as e:
                    exception[0] = e

            thread = threading.Thread(target=worker)
            thread.daemon = True
            thread.start()
            thread.join(seconds)

            if thread.is_alive():
                raise TimeoutError(f"函数 {func.__name__} 在 {seconds} 秒内未完成执行")

            if exception[0] is not None:
                raise exception[0]

            return result[0]
        return wrapper
    return decorator


def example():
    import time

    @timeout(1)
    def short_running_function():
        time.sleep(0.5)
        return "Done"

    print(short_running_function())  # this should be ok

    @timeout(1)
    def long_running_function():
        time.sleep(2)
        return "Done"

    print(long_running_function())  # this should raise a TimeoutError


if __name__ == "__main__":
    example()
