# one command to the window, in its own short-lived process, so a lost reply can never hang the typist
import sys, tkinter as tk
r = tk.Tk(); r.withdraw()
sys.stdout.write(str(r.send("tk", r.tk.call("list", *sys.argv[1:]))))
