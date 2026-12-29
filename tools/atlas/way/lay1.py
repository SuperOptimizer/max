"""lay1.py 'shell command' [N]: run a command of my own in /root/a80a on a verified laying machine, stdin passed on"""
import sys,subprocess,os; sys.path.insert(0,"strips"); import far
m=[x for x in far.machines() if x[0].startswith(sys.argv[2] if len(sys.argv)>2 else "max-spot-lay1")][0]
sys.exit(subprocess.run(far.ssh(m)+["cd /root/a80a && "+sys.argv[1]]).returncode)
