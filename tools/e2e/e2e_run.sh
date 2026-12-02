#!/bin/bash
# usage: tools/e2e/e2e_run.sh [solver]
# Isolated launch (ROS_DOMAIN_ID=77, no RViz/input), runs e2e_test.py against it,
# then tears down by anchored PID match (a plain `pkill -f "ros2 launch"` also kills the calling shell).
SOLVER=${1:-}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
LOG=${E2E_LOG:-/tmp/arm_servo_e2e_${SOLVER:-default}.log}
cd "$REPO" && source /opt/ros/humble/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=77
setsid ros2 launch arm_servo servo.launch.py input:=none rviz:=false ${SOLVER:+solver:=$SOLVER} > "$LOG" 2>&1 &
sleep 5
echo "##### solver: ${SOLVER:-config default}"
timeout 150 python3 "$HERE/e2e_test.py" 2>&1 | grep -v -i "numpy version\|warnings.warn"
pids=$(pgrep -f '^/usr/bin/python3 /opt/ros/humble/bin/ros2 launch arm_servo')
[ -n "$pids" ] && kill -INT $pids; sleep 3
pids=$(pgrep -f "^(/usr/bin/python3 $REPO/install/arm_servo/lib|/opt/ros/humble/lib/robot_state_publisher)")
[ -n "$pids" ] && kill -TERM $pids; sleep 1
echo "--- launch log ($LOG): warnings/errors"
grep -E "servo up|not moving|ERROR|raised" "$LOG" | head -8
echo "leftover processes: $(pgrep -fc "^(/usr/bin/python3 $REPO/install/arm_servo/lib|/opt/ros/humble/lib/robot_state_publisher)")"
