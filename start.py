"""Open the local app once the server is ready."""
import threading
import time
import urllib.request
import webbrowser

def browser():
    for _ in range(90):
        try:
            with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=5) as r:
                if r.status==200:
                    webbrowser.open('http://127.0.0.1:8000/')
                    return
        except OSError:
            time.sleep(1)

if __name__=='__main__':
    import uvicorn
    threading.Thread(target=browser,daemon=True).start()
    uvicorn.run("backend.main:app",host="127.0.0.1",port=8000)
