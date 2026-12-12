#!/bin/bash
# 接口冒烟测试
B=http://127.0.0.1:5000
echo "== health ==";     curl -s $B/api/health; echo
echo "== upload ==";     curl -s -F "file=@/opt/leafbot/sample_s1.png" -F "plot_code=A3" -F "plant_id=A3-009" -F "x=2.5" -F "y=4.1" $B/api/upload; echo
echo "== records ==";    curl -s "$B/api/records?plot_code=A3&size=3"; echo
echo "== stats ==";      curl -s "$B/api/stats?days=7"; echo
echo "== map ==";        curl -s "$B/api/map?plot_code=A3"; echo
echo "== live ==";       curl -s "$B/api/live"; echo
echo "== sync_batch =="; curl -s -H "Content-Type: application/json" -d '[{"plot_code":"A3","plant_id":"A3-100","x":1.1,"y":1.2,"ratio":0.08,"level":"中度"}]' $B/api/sync_batch; echo
echo "== bad_ext(txt) =="; curl -s -F "file=@/opt/leafbot/requirements.txt;filename=fake.txt" -F "plot_code=A3" $B/api/upload; echo
echo "== fake_png ==";   cp /opt/leafbot/requirements.txt /tmp/fake.png; curl -s -F "file=@/tmp/fake.png" -F "plot_code=A3" $B/api/upload; echo
echo "== too_big(11M) =="; dd if=/dev/zero of=/tmp/big.png bs=1M count=11 2>/dev/null; curl -s -F "file=@/tmp/big.png" -F "plot_code=A3" $B/api/upload; echo
echo "== missing_plot =="; curl -s -F "file=@/opt/leafbot/sample_s1.png" $B/api/upload; echo
echo "TEST_DONE"