'use client';

import { useState, useEffect, useRef } from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { RefreshCw, Play, Square, Copy, Check } from 'lucide-react';

// Tokenizer - split text into words
function tokenize(text: string): string[] {
  return text.split(/\s+/).filter(w => w.length > 0);
}

// Generate demo embedding for visualization
function getEmbedding(token: string, dim: number = 8): number[] {
  const seed = token.split('').reduce((acc, char) => acc + char.charCodeAt(0), 0);
  const embedding = [];
  for (let i = 0; i < dim; i++) {
    const value = Math.sin(seed * (i + 1) * 0.1) * 0.5;
    embedding.push(Math.round(value * 100) / 100);
  }
  return embedding;
}

// Generate positional encoding
function getPositionalEncoding(position: number, dim: number = 8): number[] {
  const encoding = [];
  for (let i = 0; i < dim; i++) {
    const value = i % 2 === 0
      ? Math.sin(position / Math.pow(10000, i / dim))
      : Math.cos(position / Math.pow(10000, (i - 1) / dim));
    encoding.push(Math.round(value * 100) / 100);
  }
  return encoding;
}

// Vector visualization
function VectorViz({ values, color = '#3b82f6', label }: { values: number[]; color?: string; label: string }) {
  const maxVal = Math.max(...values.map(Math.abs), 0.01);

  return (
    <div className="mb-2">
      <div className="text-xs text-gray-400 mb-1">{label}</div>
      <div className="flex items-end gap-px h-8">
        {values.map((val, i) => {
          const height = (Math.abs(val) / maxVal) * 100;
          const isPositive = val >= 0;
          return (
            <div key={i} className="flex-1 flex flex-col items-center">
              <div
                className="w-full rounded-sm transition-all duration-200"
                style={{
                  height: `${Math.max(height, 5)}%`,
                  backgroundColor: isPositive ? color : '#ef4444',
                }}
                title={`d${i}: ${val}`}
              />
            </div>
          );
        })}
      </div>
    </div>
  );
}

// Token display component
function TokenDisplay({ tokens }: { tokens: string[] }) {
  return (
    <div className="flex flex-wrap gap-1">
      {tokens.map((token, idx) => (
        <span
          key={idx}
          className="px-2 py-1 bg-purple-900/50 text-purple-300 text-sm rounded border border-purple-700/50 font-mono"
        >
          {token}
        </span>
      ))}
    </div>
  );
}

interface GenerationStep {
  token: string;
  tokenIndex: number;
  embedding: number[];
  probabilities: { token: string; probability: number }[];
}

export default function LLMVisualizer() {
  const [input, setInput] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);
  const [output, setOutput] = useState('');
  const [inputTokens, setInputTokens] = useState<string[]>([]);
  const [generationSteps, setGenerationSteps] = useState<GenerationStep[]>([]);
  const [currentEmbedding, setCurrentEmbedding] = useState<number[]>([]);
  const [currentProbabilities, setCurrentProbabilities] = useState<{ token: string; probability: number }[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const outputRef = useRef<HTMLDivElement>(null);

  // Update visualization when generation steps change
  useEffect(() => {
    if (generationSteps.length > 0) {
      const lastStep = generationSteps[generationSteps.length - 1];
      setCurrentEmbedding(lastStep.embedding);
      setCurrentProbabilities(lastStep.probabilities);
    }
  }, [generationSteps]);

  // Auto-scroll output
  useEffect(() => {
    if (outputRef.current) {
      outputRef.current.scrollTop = outputRef.current.scrollHeight;
    }
  }, [output]);

  const generate = async () => {
    if (!input.trim() || isGenerating) return;

    setIsGenerating(true);
    setOutput('');
    setGenerationSteps([]);
    setError(null);
    setInputTokens(tokenize(input));

    try {
      const response = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: input }),
      });

      if (!response.ok) {
        throw new Error(`Error: ${response.status}`);
      }

      const reader = response.body?.getReader();
      const decoder = new TextDecoder();

      if (!reader) {
        throw new Error('No response reader');
      }

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split('\n').filter(line => line.trim());

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const data = JSON.parse(line.slice(6));

              if (data.type === 'token') {
                setOutput(data.fullResponse);
                setGenerationSteps(prev => [...prev, {
                  token: data.token,
                  tokenIndex: data.tokenIndex,
                  embedding: data.embedding,
                  probabilities: data.probabilities,
                }]);
              } else if (data.type === 'done') {
                setOutput(data.fullResponse);
              } else if (data.type === 'error') {
                setError(data.error);
              }
            } catch (e) {
              // Skip parse errors
            }
          }
        }
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setIsGenerating(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      generate();
    }
  };

  const copyOutput = () => {
    navigator.clipboard.writeText(output);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const reset = () => {
    setInput('');
    setOutput('');
    setGenerationSteps([]);
    setInputTokens([]);
    setError(null);
    setCurrentEmbedding([]);
    setCurrentProbabilities([]);
  };

  return (
    <div className="min-h-screen bg-gray-950 text-white">
      <div className="max-w-7xl mx-auto p-4 md:p-6">
        {/* Header */}
        <header className="mb-6">
          <h1 className="text-2xl md:text-3xl font-bold bg-gradient-to-r from-blue-400 via-purple-400 to-pink-400 bg-clip-text text-transparent">
            LLM Generation Visualizer
          </h1>
          <p className="text-gray-400 mt-1 text-sm md:text-base">
            Watch your AI generate text token by token with real-time embeddings & probability visualization
          </p>
        </header>

        <div className="grid lg:grid-cols-2 gap-6">
          {/* LEFT PANEL - Input & Output */}
          <div className="space-y-4">
            {/* Input Section */}
            <div className="bg-gray-900 rounded-xl p-4 border border-gray-800">
              <div className="flex items-center justify-between mb-2">
                <label className="text-sm font-medium text-gray-300">Input Prompt</label>
                <span className="text-xs text-gray-500">Press Enter to generate</span>
              </div>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={handleKeyDown}
                  placeholder="Type your prompt here..."
                  className="flex-1 bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 text-white focus:outline-none focus:border-purple-500"
                  disabled={isGenerating}
                />
                <button
                  onClick={generate}
                  disabled={isGenerating || !input.trim()}
                  className="px-4 py-2 bg-purple-600 hover:bg-purple-700 disabled:bg-gray-700 disabled:cursor-not-allowed rounded-lg transition-colors flex items-center gap-2"
                >
                  {isGenerating ? (
                    <RefreshCw className="w-4 h-4 animate-spin" />
                  ) : (
                    <Play className="w-4 h-4" />
                  )}
                  <span className="hidden sm:inline">Generate</span>
                </button>
                <button
                  onClick={reset}
                  className="px-3 py-2 bg-gray-800 hover:bg-gray-700 rounded-lg transition-colors"
                  title="Reset"
                >
                  <Square className="w-4 h-4" />
                </button>
              </div>

              {/* Input Tokens */}
              {inputTokens.length > 0 && (
                <div className="mt-3 pt-3 border-t border-gray-800">
                  <div className="text-xs text-gray-500 mb-2">Input tokens:</div>
                  <TokenDisplay tokens={inputTokens} />
                </div>
              )}
            </div>

            {/* Output Section */}
            <div className="bg-gray-900 rounded-xl p-4 border border-gray-800">
              <div className="flex items-center justify-between mb-2">
                <label className="text-sm font-medium text-gray-300">Generated Output</label>
                {output && (
                  <button
                    onClick={copyOutput}
                    className="text-xs text-gray-400 hover:text-white flex items-center gap-1"
                  >
                    {copied ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                    {copied ? 'Copied!' : 'Copy'}
                  </button>
                )}
              </div>
              <div
                ref={outputRef}
                className="bg-gray-800 rounded-lg p-4 h-48 overflow-y-auto font-mono text-sm whitespace-pre-wrap"
              >
                {error ? (
                  <span className="text-red-400">{error}</span>
                ) : output ? (
                  <span className="text-green-300">{output}</span>
                ) : (
                  <span className="text-gray-500 italic">
                    {isGenerating ? 'Generating...' : 'Output will appear here'}
                  </span>
                )}
              </div>

              {/* Generation Stats */}
              {generationSteps.length > 0 && (
                <div className="mt-3 pt-3 border-t border-gray-800 flex gap-4 text-xs text-gray-400">
                  <span>Tokens: {generationSteps.length}</span>
                  <span>Last: <span className="text-purple-400">"{generationSteps[generationSteps.length - 1]?.token}"</span></span>
                </div>
              )}
            </div>
          </div>

          {/* RIGHT PANEL - Visualization */}
          <div className="space-y-4">
            {/* Current Token & Embedding */}
            <div className="bg-gray-900 rounded-xl p-4 border border-gray-800">
              <h3 className="text-sm font-medium text-gray-300 mb-3 flex items-center gap-2">
                <span className="w-2 h-2 bg-purple-500 rounded-full animate-pulse"></span>
                Current Token Embedding
              </h3>

              {generationSteps.length > 0 ? (
                <div className="space-y-3">
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-gray-500">Token:</span>
                    <span className="px-2 py-1 bg-purple-600 text-white text-lg font-mono rounded">
                      "{generationSteps[generationSteps.length - 1].token}"
                    </span>
                    <span className="text-xs text-gray-500">#{generationSteps[generationSteps.length - 1].tokenIndex}</span>
                  </div>

                  <div className="bg-gray-800/50 rounded-lg p-3">
                    <div className="text-xs text-gray-500 mb-1">8-dimensional embedding vector:</div>
                    <VectorViz
                      values={currentEmbedding}
                      color="#a855f7"
                      label="Embedding values"
                    />
                    <div className="flex flex-wrap gap-1 mt-2">
                      {currentEmbedding.map((v, i) => (
                        <span key={i} className={`text-xs font-mono px-1.5 py-0.5 rounded ${v >= 0 ? 'bg-green-900/50 text-green-400' : 'bg-red-900/50 text-red-400'}`}>
                          {v}
                        </span>
                      ))}
                    </div>
                  </div>

                  {/* Position + Token Embedding */}
                  <div className="grid grid-cols-2 gap-3">
                    <div className="bg-gray-800/50 rounded-lg p-3">
                      <div className="text-xs text-gray-500 mb-1">Token only:</div>
                      <VectorViz values={getEmbedding(generationSteps[generationSteps.length - 1].token)} color="#22c55e" label="Token embedding" />
                    </div>
                    <div className="bg-gray-800/50 rounded-lg p-3">
                      <div className="text-xs text-gray-500 mb-1">Position only:</div>
                      <VectorViz values={getPositionalEncoding(generationSteps.length)} color="#eab308" label="Positional encoding" />
                    </div>
                  </div>
                </div>
              ) : (
                <div className="text-gray-500 text-sm italic text-center py-8">
                  Start generating to see token embeddings
                </div>
              )}
            </div>

            {/* Probability Distribution */}
            <div className="bg-gray-900 rounded-xl p-4 border border-gray-800">
              <h3 className="text-sm font-medium text-gray-300 mb-3">
                Next Token Probability Distribution
              </h3>

              {currentProbabilities.length > 0 ? (
                <div className="space-y-2">
                  {/* Chart */}
                  <div className="h-40">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={currentProbabilities.slice(0, 6)} layout="vertical">
                        <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                        <XAxis type="number" domain={[0, 1]} tick={{ fill: '#9ca3af', fontSize: 10 }} />
                        <YAxis dataKey="token" type="category" tick={{ fill: '#9ca3af', fontSize: 10 }} width={50} />
                        <Tooltip
                          contentStyle={{ backgroundColor: '#1f2937', border: '1px solid #374151', borderRadius: '6px' }}
                          formatter={(value: number) => [`${(value * 100).toFixed(1)}%`, 'Prob']}
                        />
                        <Bar dataKey="probability" fill="#ec4899" radius={[0, 4, 4, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  {/* Probability bars */}
                  <div className="space-y-1">
                    {currentProbabilities.slice(0, 5).map((prob, idx) => (
                      <div key={idx} className="flex items-center gap-2">
                        <span className="text-xs text-gray-500 w-4">{idx + 1}.</span>
                        <span className="font-mono text-pink-400 text-sm w-12">{prob.token}</span>
                        <div className="flex-1 h-2 bg-gray-700 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-pink-500 transition-all duration-300"
                            style={{ width: `${prob.probability * 100}%` }}
                          />
                        </div>
                        <span className="text-xs text-gray-400 w-12 text-right">
                          {(prob.probability * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="text-gray-500 text-sm italic text-center py-8">
                  Probability distribution will appear here
                </div>
              )}
            </div>

            {/* Generation History */}
            {generationSteps.length > 0 && (
              <div className="bg-gray-900 rounded-xl p-4 border border-gray-800">
                <h3 className="text-sm font-medium text-gray-300 mb-3">
                  Generation History ({generationSteps.length} tokens)
                </h3>
                <div className="flex flex-wrap gap-1 max-h-32 overflow-y-auto">
                  {generationSteps.map((step, idx) => (
                    <span
                      key={idx}
                      className="px-1.5 py-0.5 bg-gray-800 text-gray-300 text-xs rounded font-mono"
                      title={`#${step.tokenIndex}`}
                    >
                      {step.token}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Flow Diagram */}
        <div className="mt-6 bg-gray-900 rounded-xl p-4 border border-gray-800">
          <h3 className="text-sm font-medium text-gray-300 mb-3">How LLM Generation Works</h3>
          <div className="flex flex-wrap items-center justify-center gap-2 md:gap-3">
            <div className="bg-gray-800 px-3 py-1.5 rounded-lg border border-gray-700 text-sm">
              <span className="text-gray-400">Input: </span>
              <span className="text-white font-mono">"{input || '...'}"</span>
            </div>
            <span className="text-gray-500">→</span>
            <div className="bg-purple-900/50 px-3 py-1.5 rounded-lg border border-purple-700 text-sm">
              <span className="text-purple-400">Tokenize</span>
            </div>
            <span className="text-gray-500">→</span>
            <div className="bg-green-900/50 px-3 py-1.5 rounded-lg border border-green-700 text-sm">
              <span className="text-green-400">Embed</span>
            </div>
            <span className="text-gray-500">→</span>
            <div className="bg-pink-900/50 px-3 py-1.5 rounded-lg border border-pink-700 text-sm">
              <span className="text-pink-400">Predict</span>
            </div>
            <span className="text-gray-500">→</span>
            <div className="bg-blue-900/50 px-3 py-1.5 rounded-lg border border-blue-700 text-sm">
              <span className="text-blue-400">Add Token</span>
            </div>
            <span className="text-gray-500">→</span>
            <div className="bg-yellow-900/50 px-3 py-1.5 rounded-lg border border-yellow-700 text-sm">
              <span className="text-yellow-400">Repeat</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
