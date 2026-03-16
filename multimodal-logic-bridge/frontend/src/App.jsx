import React, { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import axios from 'axios';
import './App.css';

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [activeTab, setActiveTab] = useState('summary');

  const onDrop = useCallback((acceptedFiles) => {
    const selectedFile = acceptedFiles[0];
    if (selectedFile) {
      setFile(selectedFile);
      setPreview(URL.createObjectURL(selectedFile));
      setError(null);
      setResult(null);
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.png', '.jpg', '.jpeg', '.webp']
    },
    maxFiles: 1
  });

  const handleSubmit = async () => {
    if (!file) return;

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', file);
    formData.append('use_llm', 'true');

    try {
      const response = await axios.post('/api/v1/process', formData, {
        headers: {
          'Content-Type': 'multipart/form-data'
        }
      });

      if (response.data.success) {
        setResult(response.data.result);
      } else {
        setError(response.data.error || 'Processing failed');
      }
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'An error occurred');
    } finally {
      setLoading(false);
    }
  };

  const renderTabContent = () => {
    if (!result) return null;

    switch (activeTab) {
      case 'summary':
        return (
          <div className="tab-panel">
            <h3>Executive Summary</h3>
            <div className="summary-text">
              {result.summary || 'No summary available'}
            </div>

            {result.task_list && result.task_list.length > 0 && (
              <>
                <h4>Task List</h4>
                <ol className="task-list">
                  {result.task_list.map((task, index) => (
                    <li key={index}>{task}</li>
                  ))}
                </ol>
              </>
            )}
          </div>
        );

      case 'graph':
        return (
          <div className="tab-panel">
            <h3>Workflow Graph</h3>
            {result.workflow_graph && (
              <div className="graph-info">
                <p><strong>Nodes:</strong> {result.workflow_graph.nodes?.length || 0}</p>
                <p><strong>Edges:</strong> {result.workflow_graph.edges?.length || 0}</p>

                <h4>Nodes</h4>
                <ul className="node-list">
                  {result.workflow_graph.nodes?.map((node, index) => (
                    <li key={index}>
                      <span className={`node-type ${node.type}`}>{node.type}</span>
                      <span className="node-label">{node.label || node.id}</span>
                    </li>
                  ))}
                </ul>

                <h4>Connections</h4>
                <ul className="edge-list">
                  {result.workflow_graph.edges?.map((edge, index) => (
                    <li key={index}>
                      {edge.source} → {edge.target}
                      {edge.label && <span className="edge-label"> ({edge.label})</span>}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        );

      case 'json':
        return (
          <div className="tab-panel">
            <h3>JSON Output</h3>
            <pre className="json-output">
              {JSON.stringify(result.json_output, null, 2)}
            </pre>
          </div>
        );

      case 'code':
        return (
          <div className="tab-panel">
            <h3>Generated Python Code</h3>
            <pre className="code-output">
              <code>{result.python_code || 'No code generated'}</code>
            </pre>
          </div>
        );

      case 'validation':
        return (
          <div className="tab-panel">
            <h3>Validation Report</h3>
            {result.validation_report ? (
              <div className="validation-report">
                <p className={result.validation_report.is_valid ? 'valid' : 'invalid'}>
                  Status: {result.validation_report.is_valid ? '✓ Valid' : '✗ Invalid'}
                </p>

                {result.validation_report.errors?.length > 0 && (
                  <>
                    <h4>Errors</h4>
                    <ul className="error-list">
                      {result.validation_report.errors.map((err, idx) => (
                        <li key={idx} className="error-item">{err}</li>
                      ))}
                    </ul>
                  </>
                )}

                {result.validation_report.warnings?.length > 0 && (
                  <>
                    <h4>Warnings</h4>
                    <ul className="warning-list">
                      {result.validation_report.warnings.map((warn, idx) => (
                        <li key={idx} className="warning-item">{warn}</li>
                      ))}
                    </ul>
                  </>
                )}
              </div>
            ) : (
              <p>No validation report available</p>
            )}
          </div>
        );

      default:
        return null;
    }
  };

  return (
    <div className="app">
      <header className="app-header">
        <h1>🧠 Multimodal Logic Bridge</h1>
        <p>Convert whiteboard flowcharts into structured digital workflows</p>
      </header>

      <main className="app-main">
        <div className="upload-section">
          <div
            {...getRootProps()}
            className={`dropzone ${isDragActive ? 'active' : ''}`}
          >
            <input {...getInputProps()} />
            {isDragActive ? (
              <p>Drop the image here...</p>
            ) : (
              <>
                <p>Drag & drop a whiteboard image here, or click to select</p>
                <p className="hint">Supports PNG, JPG, JPEG, WebP</p>
              </>
            )}
          </div>

          {preview && (
            <div className="preview-section">
              <h3>Preview</h3>
              <img src={preview} alt="Preview" className="preview-image" />
            </div>
          )}

          {file && (
            <button
              className="btn process-btn"
              onClick={handleSubmit}
              disabled={loading}
            >
              {loading ? (
                <>
                  <span className="spinner"></span> Processing...
                </>
              ) : (
                'Extract Workflow'
              )}
            </button>
          )}

          {error && (
            <div className="error">{error}</div>
          )}
        </div>

        {result && (
          <div className="results-section">
            <div className="results-header">
              <h2>Results</h2>
              {result.processing_time && (
                <span className="processing-time">
                  Processed in {result.processing_time.toFixed(2)}s
                </span>
              )}
            </div>

            <div className="tabs">
              {['summary', 'graph', 'json', 'code', 'validation'].map((tab) => (
                <button
                  key={tab}
                  className={`tab ${activeTab === tab ? 'active' : ''}`}
                  onClick={() => setActiveTab(tab)}
                >
                  {tab.charAt(0).toUpperCase() + tab.slice(1)}
                </button>
              ))}
            </div>

            <div className="tab-content">
              {renderTabContent()}
            </div>
          </div>
        )}
      </main>

      <footer className="app-footer">
        <p>Multimodal Logic Bridge v1.0.0</p>
      </footer>
    </div>
  );
}

export default App;
