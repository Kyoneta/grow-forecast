import matplotlib

# Force headless backend during pytest so Tk objects are never GC'd across FastAPI worker threads.
matplotlib.use("Agg")