from flask import Flask, request, jsonify
import subprocess
import os
import tempfile

app = Flask(__name__)

@app.route('/')
def index():
    from flask import render_template
    return render_template('compiler.html')

@app.route('/compile', methods=['POST'])
def compile_code():
    data = request.json
    code = data.get('code', '')
    language = data.get('language', 'python')
    test_cases = data.get('test_cases', [])
    
    try:
        if not test_cases:
            # Regular run without test cases
            input_data = data.get('input', '')
            if language == 'python':
                return run_python(code, input_data)
            elif language == 'java':
                return run_java(code, input_data)
        else:
            # Run with test cases
            results = []
            passed = 0
            for i, tc in enumerate(test_cases):
                if language == 'python':
                    result = run_python(code, tc['input'])
                else:
                    result = run_java(code, tc['input'])
                
                result_data = result.get_json()
                output = result_data.get('output', '').strip()
                expected = tc['expected'].strip()
                
                is_passed = output == expected and result_data.get('status') == 'success'
                if is_passed:
                    passed += 1
                
                results.append({
                    'test_case': i + 1,
                    'input': tc['input'],
                    'expected': expected,
                    'output': output,
                    'passed': is_passed,
                    'error': result_data.get('error', '')
                })
            
            return jsonify({
                'test_results': results,
                'passed': passed,
                'total': len(test_cases),
                'status': 'success' if passed == len(test_cases) else 'partial'
            })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def run_python(code, input_data):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        temp_file = f.name
    
    try:
        result = subprocess.run(
            ['python', temp_file],
            input=input_data,
            capture_output=True,
            text=True,
            timeout=5
        )
        return jsonify({
            'output': result.stdout,
            'error': result.stderr,
            'status': 'success' if result.returncode == 0 else 'error'
        })
    finally:
        os.unlink(temp_file)

def run_java(code, input_data):
    class_name = 'Main'
    temp_dir = tempfile.mkdtemp()
    java_file = os.path.join(temp_dir, f'{class_name}.java')
    
    with open(java_file, 'w') as f:
        f.write(code)
    
    try:
        # Compile
        compile_result = subprocess.run(
            ['javac', java_file],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        if compile_result.returncode != 0:
            return jsonify({
                'output': '',
                'error': compile_result.stderr,
                'status': 'compilation_error'
            })
        
        # Run
        run_result = subprocess.run(
            ['java', '-cp', temp_dir, class_name],
            input=input_data,
            capture_output=True,
            text=True,
            timeout=5
        )
        
        return jsonify({
            'output': run_result.stdout,
            'error': run_result.stderr,
            'status': 'success' if run_result.returncode == 0 else 'error'
        })
    finally:
        for file in os.listdir(temp_dir):
            os.unlink(os.path.join(temp_dir, file))
        os.rmdir(temp_dir)

if __name__ == '__main__':
    app.run(port=5001, debug=False)
