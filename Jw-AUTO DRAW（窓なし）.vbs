' Double-click: opens Jw-AUTO DRAW in its own window (falls back to the browser if pywebview is missing) WITHOUT a black console window.
' First run: if the required parts (requirements.txt) are not installed, they are installed automatically (a console window is shown while installing; needs internet, once).
' The program stops when the window is closed.
' If Python cannot be started, a message is shown. (The .bat file next to this one shows the error in a console window.)
Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
py = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%") & "\Microsoft\WindowsApps\py.exe"
If Not fso.FileExists(py) Then py = "py"
chk = """" & py & """ -3.13 -I -c ""import cv2, numpy, shapely, PIL, ezjww, pypdfium2, pypdf, reportlab, webview, rapidocr_onnxruntime"""
If sh.Run(chk, 0, True) <> 0 Then
  inst = """" & py & """ -3.13 -m pip install -r """ & dir & "\requirements.txt"""
  If sh.Run(inst, 1, True) <> 0 Then
    MsgBox "The required parts could not be installed. Check the internet connection and run this file again." & vbCrLf & "Use the .bat file next to this one to see the error message.", 48, "Jw-AUTO DRAW"
    WScript.Quit 1
  End If
End If
cmd = """" & py & """ -3.13 -I """ & dir & "\scripts\autodraw_window.py"" --auto-exit"
rc = sh.Run(cmd, 0, True)
If rc <> 0 Then
  MsgBox "The drawing screen could not be started (Python 3.13 and 'py' are required)." & vbCrLf & "Use the .bat file next to this one to see the error message.", 48, "Jw-AUTO DRAW"
End If
