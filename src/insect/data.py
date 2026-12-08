def cache_one(path, out_path, target_sr):
    if out_path.exists():
        return "skipped"
    try:
        

        
        return "ok"
    except Exception as e:
        return f"error: {e}"