import os
def done(N):
    """the boxes of strip N whose maps are here whole"""
    return {d.split("-",1)[1] for k in ("look","in") if os.path.isdir(f"strips/{N}/{k}") for d in os.listdir(f"strips/{N}/{k}") if "-PHerc" in d and not d.endswith(".new")}
