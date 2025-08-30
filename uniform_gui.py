# uniform_gui.py (improved)

import sys, os, json, cv2, numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

CONFIG_PATH = "config.json"

# ----------------- Utilities -----------------
def load_config(path=CONFIG_PATH):
    if os.path.exists(path):
        with open(path, "r") as f:
            cfg = json.load(f)
    else:
        cfg = {
            "roles": [],
            "detection_confidence": 0.35,
            "kmeans_clusters": 3,
            "match_tolerance": 60,
            "match_threshold_ratio": 0.18
        }
        save_config(cfg, path)
    return cfg

def save_config(cfg, path=CONFIG_PATH):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)

def dominant_colors_kmeans(bgr_img, k=3, sample_max=2000):
    if bgr_img is None or bgr_img.size == 0:
        return []
    pixels = bgr_img.reshape(-1, 3)
    if len(pixels) > sample_max:
        idx = np.random.choice(len(pixels), sample_max, replace=False)
        pixels = pixels[idx]
    kmeans = KMeans(n_clusters=max(1, k), n_init=5, random_state=0).fit(pixels)
    centers = kmeans.cluster_centers_.astype(int)
    labels, counts = np.unique(kmeans.labels_, return_counts=True)
    order = np.argsort(-counts)
    centers = centers[order]
    return centers.tolist()

def bgr_distance(c1, c2):
    return float(np.linalg.norm(np.array(c1, dtype=float) - np.array(c2, dtype=float)))

def fraction_pixels_close(bgr_roi, target_bgr, tol):
    if bgr_roi.size == 0:
        return 0.0
    diff = np.linalg.norm(bgr_roi.astype(float) - np.array(target_bgr, dtype=float), axis=2)
    return float(np.count_nonzero(diff <= tol)) / diff.size

# ----------------- Worker Thread -----------------
class ModelLoader(QtCore.QThread):
    finished = QtCore.pyqtSignal(object)
    def run(self):
        try:
            model = YOLO("yolov8n.pt")
            self.finished.emit(model)
        except Exception as e:
            print("[WARN] Could not load YOLO:", e)
            self.finished.emit(None)

# ----------------- Main Application -----------------
class UniformMonitorApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Uniform Monitor — PyQt5")
        self.cfg = load_config()
        self.roles = self.cfg.get("roles", [])
        self.conf = float(self.cfg.get("detection_confidence", 0.35))
        self.k_clusters = int(self.cfg.get("kmeans_clusters", 3))
        self.match_tol = float(self.cfg.get("match_tolerance", 60))
        self.match_threshold = float(self.cfg.get("match_threshold_ratio", 0.18))

        # YOLO model (load async)
        self.model = None
        self.loader = ModelLoader()
        self.loader.finished.connect(self.on_model_loaded)
        self.loader.start()

        # Video capture
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QtWidgets.QMessageBox.critical(self, "Camera error", "Cannot open camera.")
            sys.exit(1)

        # UI + state
        self.init_ui()
        self.last_frame = None
        self.detections = []
        self.add_mode = False
        self.remove_mode = False

        # Timer
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    # ----------------- UI -----------------
    def init_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        # Left video area
        left = QtWidgets.QVBoxLayout()
        layout.addLayout(left, 2)
        self.video_label = QtWidgets.QLabel("Loading camera...")
        self.video_label.setFixedSize(800, 600)
        self.video_label.setStyleSheet("background:black; color:white;")
        self.video_label.setAlignment(Qt.AlignCenter)
        left.addWidget(self.video_label)
        self.status_label = QtWidgets.QLabel("Status: ready")
        left.addWidget(self.status_label)

        # Right controls
        right = QtWidgets.QVBoxLayout()
        layout.addLayout(right, 1)

        right.addWidget(QtWidgets.QLabel("Roles:"))
        self.role_list = QtWidgets.QListWidget()
        right.addWidget(self.role_list)

        btns = QtWidgets.QHBoxLayout()
        self.add_btn = QtWidgets.QPushButton("Add Role (A)")
        self.edit_btn = QtWidgets.QPushButton("Edit")
        self.remove_btn = QtWidgets.QPushButton("Remove (R)")
        btns.addWidget(self.add_btn); btns.addWidget(self.edit_btn); btns.addWidget(self.remove_btn)
        right.addLayout(btns)
        self.save_btn = QtWidgets.QPushButton("Save Config (S)")
        right.addWidget(self.save_btn)

        # Sliders
        for text, minv, maxv, val, slot in [
            ("Detection Confidence", 1, 90, int(self.conf*100), self.on_conf_changed),
            ("K-Means Clusters", 1, 6, self.k_clusters, self.on_k_changed),
            ("Match Tolerance", 10, 200, int(self.match_tol), self.on_tol_changed),
            ("Match Threshold (%)", 1, 100, int(self.match_threshold*100), self.on_ratio_changed),
        ]:
            right.addWidget(QtWidgets.QLabel(text))
            s = QtWidgets.QSlider(Qt.Horizontal); s.setMinimum(minv); s.setMaximum(maxv); s.setValue(val)
            s.valueChanged.connect(slot)
            right.addWidget(s)

        # Counts
        right.addWidget(QtWidgets.QLabel("Counts:"))
        self.counts_area = QtWidgets.QTextEdit(); self.counts_area.setReadOnly(True)
        right.addWidget(self.counts_area)

        # Shortcuts
        QtWidgets.QShortcut(QtGui.QKeySequence("A"), self, self.on_add_role_clicked)
        QtWidgets.QShortcut(QtGui.QKeySequence("R"), self, self.on_remove_role_clicked)
        QtWidgets.QShortcut(QtGui.QKeySequence("S"), self, self.on_save_config)
        QtWidgets.QShortcut(QtGui.QKeySequence("Q"), self, self.close)

        # Signals
        self.add_btn.clicked.connect(self.on_add_role_clicked)
        self.edit_btn.clicked.connect(self.on_edit_role)
        self.remove_btn.clicked.connect(self.on_remove_role_clicked)
        self.save_btn.clicked.connect(self.on_save_config)
        self.role_list.itemClicked.connect(self.on_role_selected)
        self.video_label.mousePressEvent = self.on_video_click

        self.refresh_role_list()

    # ----------------- Callbacks -----------------
    def on_model_loaded(self, model):
        self.model = model
        self.status_label.setText("YOLO loaded." if model else "YOLO failed, fallback mode.")

    def refresh_role_list(self):
        self.role_list.clear()
        for r in self.roles:
            self.role_list.addItem(f"{r['name']} : {r.get('colors',[])}")
        self.counts_area.setText("")

    def on_conf_changed(self, v): self.conf=v/100; self.status_label.setText(f"Conf {self.conf:.2f}")
    def on_k_changed(self, v): self.k_clusters=v; self.status_label.setText(f"K {v}")
    def on_tol_changed(self, v): self.match_tol=v; self.status_label.setText(f"Tol {v}")
    def on_ratio_changed(self, v): self.match_threshold=v/100; self.status_label.setText(f"Ratio {self.match_threshold:.2f}")

    def on_add_role_clicked(self):
        self.add_mode=True; self.status_label.setText("Click a person box to set role color.")

    def on_edit_role(self):
        item=self.role_list.currentItem()
        if not item: return
        idx=self.role_list.currentRow()
        role=self.roles[idx]
        name,ok=QtWidgets.QInputDialog.getText(self,"Edit Role","Role name:",text=role["name"])
        if ok and name: role["name"]=name; self.refresh_role_list()

    def on_remove_role_clicked(self,*a):
        item=self.role_list.currentItem()
        if item:
            idx=self.role_list.currentRow()
            self.status_label.setText(f"Removed {self.roles[idx]['name']}")
            self.roles.pop(idx); self.refresh_role_list()

    def on_save_config(self):
        self.cfg.update({
            "roles": self.roles,
            "detection_confidence": self.conf,
            "kmeans_clusters": self.k_clusters,
            "match_tolerance": self.match_tol,
            "match_threshold_ratio": self.match_threshold})
        save_config(self.cfg)
        self.status_label.setText("Config saved.")

    def on_role_selected(self,item): self.status_label.setText(f"Selected {item.text()}")

    def on_video_click(self,event):
        if not self.add_mode or self.last_frame is None: return
        x=int(event.pos().x()*self.last_frame.shape[1]/self.video_label.width())
        y=int(event.pos().y()*self.last_frame.shape[0]/self.video_label.height())
        clicked=None
        for (x1,y1,x2,y2) in self.detections:
            if x1<=x<=x2 and y1<=y<=y2: clicked=(x1,y1,x2,y2); break
        if not clicked: self.status_label.setText("Click inside a box."); return
        x1,y1,x2,y2=clicked
        torso=self.last_frame[int(y1+0.25*(y2-y1)):int(y1+0.8*(y2-y1)), x1:x2]
        centers=dominant_colors_kmeans(torso,k=self.k_clusters)
        if not centers: return
        # let user pick via Qt color dialog
        qcolor=QtWidgets.QColorDialog.getColor(QtGui.QColor(*centers[0][::-1]),self,"Pick uniform color")
        if not qcolor.isValid(): return
        col=[qcolor.blue(),qcolor.green(),qcolor.red()] # BGR order
        name,ok=QtWidgets.QInputDialog.getText(self,"New Role","Role name:")
        if ok and name:
            self.roles.append({"name":name.strip(),"colors":[col]})
            self.refresh_role_list()
            self.status_label.setText(f"Added {name.strip()} with {col}")
        self.add_mode=False

    # ----------------- Main Loop -----------------
    def update_frame(self):
        ret,frame=self.cap.read()
        if not ret: return
        self.last_frame=frame.copy()
        h,w=frame.shape[:2]
        detections=[]
        if self.model:
            try:
                results=self.model(frame,classes=[0],conf=self.conf,verbose=False)
                for r in results:
                    for b in r.boxes or []:
                        x1,y1,x2,y2=map(int,b.xyxy[0].tolist())
                        detections.append((max(0,x1),max(0,y1),min(w-1,x2),min(h-1,y2)))
            except Exception as e:
                print("[YOLO ERR]",e)
        else:
            detections=[(int(w*0.2),int(h*0.1),int(w*0.8),int(h*0.9))]
        self.detections=detections

        counts={r["name"]:0 for r in self.roles}; counts["Visitor"]=0
        for (x1,y1,x2,y2) in detections:
            torso=frame[int(y1+0.25*(y2-y1)):int(y1+0.8*(y2-y1)),x1:x2]
            assigned="Visitor"; centers=[]
            if torso.size:
                centers=dominant_colors_kmeans(torso,self.k_clusters)
                for role in self.roles:
                    for ref in role.get("colors",[]):
                        for c in centers:
                            if bgr_distance(c,ref)<=self.match_tol and \
                               fraction_pixels_close(torso,ref,self.match_tol)>=self.match_threshold:
                                assigned=role["name"]; break
                        if assigned!= "Visitor": break
                    if assigned!= "Visitor": break
            counts[assigned]=counts.get(assigned,0)+1
            box_col=(0,200,50) if assigned!="Visitor" else (0,80,200)
            cv2.rectangle(frame,(x1,y1),(x2,y2),box_col,2)
            cv2.putText(frame,assigned,(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.7,box_col,2)
        self.counts_area.setText("\n".join(f"{k}:{v}" for k,v in counts.items()))

        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        qimg=QtGui.QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QtGui.QImage.Format_RGB888)
        pix=QtGui.QPixmap.fromImage(qimg).scaled(self.video_label.width(),self.video_label.height(),Qt.KeepAspectRatio)
        self.video_label.setPixmap(pix)

    def closeEvent(self,e):
        self.timer.stop(); self.cap.release()
        self.on_save_config(); e.accept()

def main():
    app=QtWidgets.QApplication(sys.argv)
    win=UniformMonitorApp(); win.show()
    sys.exit(app.exec_())

if __name__=="__main__":
    main()
