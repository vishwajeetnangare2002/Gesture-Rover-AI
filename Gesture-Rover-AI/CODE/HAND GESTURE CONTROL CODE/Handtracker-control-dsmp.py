import cv2
import mediapipe as mp
import math
import socket

#  Robot Configuration 

ROBOT_ADDRESS_PORT = ("192.168.137.230", 12345)

#   MediaPipe Hands 

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

#  Initialize VideoCapture 

cap = cv2.VideoCapture(1)  
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Window Setup 

cv2.namedWindow('Hand Tracking', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Hand Tracking', 1280, 720)

# Frame & Box Setup 

WIDTH = 1280
HEIGHT = 720
CENTER_X = WIDTH // 2
CENTER_Y = HEIGHT // 2

TOP_BOX = ((CENTER_X - 100, 0), (CENTER_X + 100, 200))
BOTTOM_BOX = ((CENTER_X - 100, HEIGHT - 200), (CENTER_X + 100, HEIGHT))

#  Global Variables 
turn = False
last_command = None  # To avoid repeated Stop commands

#  Function to send command 
def send_to_robot(move: str):
    """Send a command to the robot via UDP."""
    global last_command
    if move != last_command:  # Only send if the command is different
        msg = f"{move},100,0,0,0"
        bytesToSend = msg.encode()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(bytesToSend, ROBOT_ADDRESS_PORT)
        print(f"Sent to robot: {msg}")
        last_command = move

#  Main Loop 

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    frame = cv2.flip(frame, 1)  # Mirror image
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    hand_label = ""
    action_label = ""

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get landmark coordinates

            landmarks = [(int(lm.x * WIDTH), int(lm.y * HEIGHT)) for lm in hand_landmarks.landmark]

            # Calculate wrist-middle angle for rotation
            wrist = landmarks[0]
            middle_mcp = landmarks[9]
            angle = math.degrees(math.atan2(wrist[1] - middle_mcp[1], wrist[0] - middle_mcp[0])) - 90
            if angle <= -180:
                angle += 360
            elif angle > 180:
                angle -= 360

            # Determine left/right turn

            if angle > 20:
                hand_label = "Right"
                turn = True
                send_to_robot("r")
            elif angle < -20:
                hand_label = "Left"
                turn = True
                send_to_robot("l")
            else:
                turn = False

            # Check top/bottom box positions

            m9_in_top = TOP_BOX[0][0] < landmarks[9][0] < TOP_BOX[1][0] and TOP_BOX[0][1] < landmarks[9][1] < TOP_BOX[1][1]
            m13_in_top = TOP_BOX[0][0] < landmarks[13][0] < TOP_BOX[1][0] and TOP_BOX[0][1] < landmarks[13][1] < TOP_BOX[1][1]
            m9_in_bottom = BOTTOM_BOX[0][0] < landmarks[9][0] < BOTTOM_BOX[1][0] and BOTTOM_BOX[0][1] < landmarks[9][1] < BOTTOM_BOX[1][1]
            m13_in_bottom = BOTTOM_BOX[0][0] < landmarks[13][0] < BOTTOM_BOX[1][0] and BOTTOM_BOX[0][1] < landmarks[13][1] < BOTTOM_BOX[1][1]

            if m9_in_top and m13_in_top:
                action_label = "Forward"
                send_to_robot("f")
            elif m9_in_bottom and m13_in_bottom:
                action_label = "Back"
                send_to_robot("b")
            elif not turn:
                action_label = "Stop"
                send_to_robot("s")

            # Display info on frame

            cv2.putText(frame, f"Rotation: {angle:.2f}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, action_label, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, hand_label, (landmarks[0][0], landmarks[0][1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Draw top and bottom boxes

    cv2.rectangle(frame, TOP_BOX[0], TOP_BOX[1], (0, 0, 255), 2)
    cv2.rectangle(frame, BOTTOM_BOX[0], BOTTOM_BOX[1], (0, 0, 255), 2)

    # Show the frame
    cv2.imshow("Hand Tracking", frame)

    # Press 'q' to stop robot and exit
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        send_to_robot("s")  # Stop robot
        break


cap.release()
cv2.destroyAllWindows()
