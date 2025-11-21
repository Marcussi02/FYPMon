
"""
This defines the style of the main window.
"""

stylesheet = '''
    QWidget {
        background-color: #f0f0f0;
    }
    QPushButton {
        background-color: #2D98DA;
        color: white;
        border: none;
        border-radius: 4px;
        padding: 8px;
        font-size: 14px;
        font-weight: 600;
    }
    QPushButton:hover {
        background-color: #4EB3FF;
    }
    QPushButton:pressed {
        background-color: #1C6BA0;
    }
    QProgressBar {
        border: 1px solid #2D98DA;
        border-radius: 4px;
        text-align: center;
    }
    QProgressBar::chunk {
        background-color: #2D98DA;
        border-radius: 4px;
    }
    QVideoWidget {
        background-color: black;
    }
    QCheckBox {
        font-size: 14px;
        font-weight: 600;
        spacing: 4px;
    }
    QCheckBox::indicator {
        width: 20px;
        height: 20px;
    }
    QRadioButton {
        font-size: 14px;
        font-weight: 600;
        spacing: 4px;
    }
    QRadioButton::indicator {
        width: 20px;
        height: 20px;
    }
    QLabel {
        font-size: 14px;
        font-weight:600;
    }
'''