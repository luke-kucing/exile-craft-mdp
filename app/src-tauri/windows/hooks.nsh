!macro NSIS_HOOK_PREINSTALL
  ; Cleanly stop any running instance before overwriting files during in-place upgrade
  nsExec::ExecToLog 'taskkill /f /im "${MAINBINARYNAME}.exe"'
!macroend
