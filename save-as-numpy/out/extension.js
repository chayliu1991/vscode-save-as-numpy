"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.activate = activate;
exports.deactivate = deactivate;
const vscode = require("vscode");
function activate(context) {
    const saveSelectedCmd = vscode.commands.registerCommand('saveAsNumpy.saveSelected', async () => {
        const session = vscode.debug.activeDebugSession;
        if (!session) {
            vscode.window.showWarningMessage('Start a Python debug session first.');
            return;
        }
        const editor = vscode.window.activeTextEditor;
        if (!editor)
            return;
        const selection = editor.selection;
        const varName = editor.document.getText(selection).trim();
        // Validate variable name (basic Python identifier)
        if (!varName || !/^[a-zA-Z_]\w*$/.test(varName)) {
            vscode.window.showErrorMessage('Please select a valid Python variable name.');
            return;
        }
        try {
            // Get current thread and top stack frame
            const threadsResponse = await session.customRequest('threads');
            const threadId = threadsResponse?.threads?.[0]?.id;
            if (threadId === undefined)
                throw new Error('No active thread found.');
            const stackTraceResponse = await session.customRequest('stackTrace', { threadId });
            const frameId = stackTraceResponse?.stackFrames?.[0]?.id;
            if (frameId === undefined)
                throw new Error('No stack frame found.');
            // Inject smart saving code into debug context
            const saveCode = `
import sys, os
_save_dir = os.path.join(os.getcwd(), 'tmp')
os.makedirs(_save_dir, exist_ok=True)

try:
    _val = ${varName}
    
    # Attempt to convert to numpy array
    _arr = None
    _type_str = str(type(_val))
    
    # Case 1: numpy.ndarray
    if _type_str == "<class 'numpy.ndarray'>":
        _arr = _val
    
    # Case 2: torch.Tensor (including GPU)
    elif 'torch' in _type_str and hasattr(_val, 'numpy'):
        try:
            _temp = _val
            if hasattr(_temp, 'detach'):
                _temp = _temp.detach()
            if hasattr(_temp, 'cpu'):
                _temp = _temp.cpu()
            _arr = _temp.numpy()
        except Exception as e:
            pass  # fallback below
    
    # Case 3: other array-like (list, tuple, etc.)
    if _arr is None:
        try:
            import numpy as np
            _arr = np.asarray(_val)
            if str(type(_arr)) != "<class 'numpy.ndarray'>":
                _arr = None
        except:
            _arr = None

    if _arr is not None:
        _path = os.path.join(_save_dir, "${varName}.npy")
        import numpy as np
        np.save(_path, _arr)
        print(f"[Save-as-Numpy] Saved '${varName}' to {_path}", file=sys.stderr)
    else:
        print(f"[Save-as-Numpy] '${varName}' cannot be converted to numpy array", file=sys.stderr)

except NameError:
    print(f"[Save-as-Numpy] Variable '${varName}' not found in current scope", file=sys.stderr)
except Exception as e:
    print(f"[Save-as-Numpy] Error: {e}", file=sys.stderr)
finally:
    # Clean up temporary names if they exist
    for _name in ['_val', '_arr', '_save_dir', '_temp', 'np', 'os', 'sys']:
        if _name in locals():
            del locals()[_name]
`;
            await session.customRequest('evaluate', {
                expression: saveCode,
                frameId: frameId,
                context: 'repl'
            });
        }
        catch (err) {
            console.error('Save-as-Numpy error:', err);
            vscode.window.showErrorMessage(`Save failed: ${err.message}`);
        }
    });
    context.subscriptions.push(saveSelectedCmd);
}
function deactivate() { }
//# sourceMappingURL=extension.js.map