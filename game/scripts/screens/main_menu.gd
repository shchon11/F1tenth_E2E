## 메인 화면 바인딩: 지금 고른 조합(차·코스·드라이버)과 메뉴 단추만. 배치는 scenes/screens/main_menu.tscn.
extends Control

signal run_pressed
signal quit_pressed
signal courses_pressed
signal garage_pressed
signal records_pressed
signal training_pressed
signal settings_pressed


func _ready() -> void:
	_texts()
	%Run.pressed.connect(func(): run_pressed.emit())
	$Menu/Courses.pressed.connect(func(): courses_pressed.emit())    # M2: 코스 화면이 생겨 켬
	$Menu/Garage.pressed.connect(func(): garage_pressed.emit())      # M3: 차고
	$Menu/Records.pressed.connect(func(): records_pressed.emit())    # M3: 기록
	$Menu/Training.pressed.connect(func(): training_pressed.emit())  # M5: 훈련
	%Quit.pressed.connect(func(): quit_pressed.emit())
	%Settings.pressed.connect(func(): settings_pressed.emit())   # (12-01) 설정: 그래픽 품질·앱 설정
	# 실행기(tenth-launch)의 자동 갱신 결과 한 줄(--update-note): "업데이트 확인 실패", "업데이트에 필요: torch 2.10 이상 ..."
	set_note(String(App.arg("update-note", "")))


## 글자는 문구 한 곳(Copy)에서. 장면 파일의 글자는 편집기에서 보이는 같은 값
func _texts() -> void:
	%Run.text = Copy.MAIN_DRIVE
	$Menu/Garage.text = Copy.MAIN_GARAGE
	$Menu/Courses.text = Copy.MAIN_COURSES
	$Menu/Training.text = Copy.MAIN_TRAINING
	$Menu/Records.text = Copy.MAIN_RECORDS
	%Settings.text = Copy.MAIN_SETTINGS
	%Quit.text = Copy.MAIN_QUIT
	($Now/Car/N as Label).text = Copy.CAR
	($Now/Course/N as Label).text = Copy.COURSE
	($Now/Driver/N as Label).text = Copy.DRIVER


## 오른쪽 아래 구석 한 줄(값만). 빈 문자열이면 숨김
func set_note(text: String) -> void:
	%Note.text = text
	%Note.visible = text != ""


func bind_now(car: String, course: String, driver: String) -> void:
	%NowCar.text = car
	%NowCourse.text = course
	%NowDriver.text = driver


func set_message(text: String) -> void:
	%Message.text = text


func focus_default() -> void:
	%Run.grab_focus()
