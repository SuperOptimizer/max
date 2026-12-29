#!/bin/bash
# wait.sh PATTERN: until /root/ph1/p1.log has a new line of PATTERN, or a failure, or no log was written for 10 min, or the script is gone
R="sh ../r.sh"; n0=$($R "grep -c '$1' /root/ph1/p1.log" </dev/null 2>/dev/null); no=0
while :; do r=$($R "cd /root/ph1; echo \$(grep -c '$1' p1.log) \$(grep -c 'PH1FAILED\|GATEPASSED\|PH1DONE' p1.log) \$(( \$(date +%s) - \$(stat -c %Y \$(ls -t s1.log s2.log look-*.txt floor-*.txt p1.log ev/*.log 2>/dev/null | head -1)) ))" </dev/null 2>/dev/null) || { no=$((no+1)); [ $no -ge 15 ] && { echo "NO ANSWER"; break; }; sleep 40; continue; }
  no=0; read -r a b c <<< "$r"; [ "${a:-0}" -gt "${n0:-0}" ] || [ "${b:-0}" -gt 0 ] || [ "${c:-0}" -gt 600 ] && break; sleep 40; done
$R 'cd /root/ph1; tail -8 p1.log; cat $(ls -t look-*.txt | head -1); cat s1/val.tsv | tail -5; tail -4 s2/val.tsv 2>/dev/null; grep "^step" $(ls -t s1.log s2.log 2>/dev/null | head -1) | tail -1; date -u'
