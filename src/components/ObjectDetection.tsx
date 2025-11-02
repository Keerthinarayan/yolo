import React, { useRef, useEffect, useState } from 'react';
import Webcam from 'react-webcam';
import * as tf from '@tensorflow/tfjs';
import * as cocossd from '@tensorflow-models/coco-ssd';
import { AlertTriangle, Camera, Upload, Video, Settings } from 'lucide-react';

const ObjectDetection = () => {
  const webcamRef = useRef<Webcam>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const detectInterval = useRef<number | null>(null);
  const [model, setModel] = useState<cocossd.ObjectDetection | null>(null);
  const [isDetecting, setIsDetecting] = useState(false);
  const [warning, setWarning] = useState(false);
  const [useWebcam, setUseWebcam] = useState(true);
  const [videoFile, setVideoFile] = useState<string | null>(null);
  const [modelLoading, setModelLoading] = useState(true);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [fps, setFps] = useState(30);
  const [showSettings, setShowSettings] = useState(false);

  // Get available cameras
  useEffect(() => {
    const getDevices = async () => {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(device => device.kind === 'videoinput');
        setDevices(videoDevices);
        if (videoDevices.length > 0) {
          setSelectedDeviceId(videoDevices[0].deviceId);
        }
      } catch (error) {
        console.error('Error getting devices:', error);
      }
    };
    getDevices();
  }, []);

  useEffect(() => {
    const loadModel = async () => {
      try {
        setModelLoading(true);
        await tf.ready();
        await tf.setBackend('webgl');
        const loadedModel = await cocossd.load({
          base: 'mobilenet_v2'
        });
        setModel(loadedModel);
        setModelLoading(false);
        console.log('Model loaded successfully');
      } catch (error) {
        console.error('Error loading model:', error);
        setModelLoading(false);
      }
    };
    loadModel();

    return () => {
      try {
        tf.engine().disposeVariables();
      } catch (error) {
        console.error('Error cleaning up TensorFlow resources:', error);
      }
    };
  }, []);

  const handleVideoUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      const videoUrl = URL.createObjectURL(file);
      setVideoFile(videoUrl);
      setUseWebcam(false);
      setIsDetecting(false);
    }
  };

  const drawDetections = (
    ctx: CanvasRenderingContext2D,
    predictions: cocossd.DetectedObject[]
  ) => {
    let hasObstacle = false;
    predictions.forEach(prediction => {
      const dangerousObjects = ['person', 'car', 'truck', 'dog', 'cat', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'bicycle', 'motorcycle'];
      if (dangerousObjects.includes(prediction.class)) {
        hasObstacle = true;
        
        ctx.strokeStyle = '#FF0000';
        ctx.lineWidth = 4;
        ctx.strokeRect(
          prediction.bbox[0],
          prediction.bbox[1],
          prediction.bbox[2],
          prediction.bbox[3]
        );
        
        const text = `${prediction.class} - ${Math.round(prediction.score * 100)}%`;
        ctx.font = 'bold 18px Arial';
        const textWidth = ctx.measureText(text).width;
        ctx.fillStyle = 'rgba(255, 0, 0, 0.7)';
        ctx.fillRect(
          prediction.bbox[0],
          prediction.bbox[1] > 20 ? prediction.bbox[1] - 20 : 0,
          textWidth + 10,
          25
        );

        ctx.fillStyle = '#FFFFFF';
        ctx.fillText(
          text,
          prediction.bbox[0] + 5,
          prediction.bbox[1] > 20 ? prediction.bbox[1] - 5 : 15
        );
      }
    });
    return hasObstacle;
  };

  const detect = async () => {
    if (!model || (!webcamRef.current && !videoRef.current) || !canvasRef.current) return;

    const videoElement = useWebcam ? webcamRef.current.video : videoRef.current;
    if (!videoElement) return;

    if (!useWebcam && videoElement.paused) {
      try {
        await videoElement.play();
      } catch (error) {
        console.error('Error playing video:', error);
        return;
      }
    }

    const videoWidth = videoElement.videoWidth;
    const videoHeight = videoElement.videoHeight;
    
    canvasRef.current.width = videoWidth;
    canvasRef.current.height = videoHeight;
    
    const ctx = canvasRef.current.getContext('2d', { alpha: false });
    if (!ctx) return;

    const runDetection = async () => {
      if (!videoElement || !ctx || !isDetecting) return;
      
      ctx.drawImage(videoElement, 0, 0, videoWidth, videoHeight);
      
      try {
        const predictions = await model.detect(videoElement, undefined, 0.5);
        const hasObstacle = drawDetections(ctx, predictions);
        setWarning(hasObstacle);
        tf.dispose(predictions);
      } catch (error) {
        console.error('Detection error:', error);
      }
      
      if (isDetecting) {
        detectInterval.current = window.setTimeout(runDetection, 1000 / fps);
      }
    };

    runDetection();
  };

  const toggleDetection = () => {
    setIsDetecting(prev => !prev);
  };

  useEffect(() => {
    if (isDetecting) {
      detect();
    } else {
      if (detectInterval.current) {
        clearTimeout(detectInterval.current);
      }
      if (!useWebcam && videoRef.current) {
        videoRef.current.pause();
      }
    }
  }, [isDetecting]);

  const toggleVideoSource = () => {
    setUseWebcam(prev => !prev);
    setIsDetecting(false);
    setWarning(false);
    if (detectInterval.current) {
      clearTimeout(detectInterval.current);
    }
    if (videoRef.current) {
      videoRef.current.pause();
    }
  };

  useEffect(() => {
    return () => {
      if (detectInterval.current) {
        clearTimeout(detectInterval.current);
      }
      if (videoFile) {
        URL.revokeObjectURL(videoFile);
      }
    };
  }, [videoFile]);

  return (
    <div className="relative min-h-screen bg-gray-900 p-8">
      <div className="max-w-4xl mx-auto">
        <div className="mb-8 text-center">
          <h1 className="text-3xl font-bold text-white mb-4">
            Railway Track Obstacle Detection System
          </h1>
          
          {modelLoading ? (
            <div className="text-white mb-4">Loading model...</div>
          ) : (
            <div className="flex flex-col gap-4 items-center">
              <div className="flex gap-4">
                <button
                  onClick={toggleVideoSource}
                  className="px-6 py-3 rounded-lg font-semibold flex items-center justify-center gap-2 bg-blue-500 hover:bg-blue-600 text-white"
                >
                  {useWebcam ? <Upload className="w-5 h-5" /> : <Camera className="w-5 h-5" />}
                  {useWebcam ? 'Switch to Video File' : 'Switch to Webcam'}
                </button>
                
                <button
                  onClick={() => setShowSettings(!showSettings)}
                  className="px-6 py-3 rounded-lg font-semibold flex items-center justify-center gap-2 bg-gray-600 hover:bg-gray-700 text-white"
                >
                  <Settings className="w-5 h-5" />
                  Settings
                </button>

                {!useWebcam && (
                  <label className="px-6 py-3 rounded-lg font-semibold flex items-center justify-center gap-2 bg-purple-500 hover:bg-purple-600 cursor-pointer text-white">
                    <Video className="w-5 h-5" />
                    Choose Video
                    <input
                      type="file"
                      accept="video/*"
                      onChange={handleVideoUpload}
                      className="hidden"
                    />
                  </label>
                )}
              </div>

              {showSettings && (
                <div className="bg-gray-800 p-4 rounded-lg w-full max-w-md">
                  <h3 className="text-white font-semibold mb-4">Settings</h3>
                  
                  {useWebcam && devices.length > 0 && (
                    <div className="mb-4">
                      <label className="text-white block mb-2">Camera Source:</label>
                      <select
                        value={selectedDeviceId}
                        onChange={(e) => setSelectedDeviceId(e.target.value)}
                        className="w-full p-2 rounded bg-gray-700 text-white"
                      >
                        {devices.map((device) => (
                          <option key={device.deviceId} value={device.deviceId}>
                            {device.label || `Camera ${device.deviceId.slice(0, 5)}...`}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                  
                  <div>
                    <label className="text-white block mb-2">FPS: {fps}</label>
                    <input
                      type="range"
                      min="1"
                      max="60"
                      value={fps}
                      onChange={(e) => setFps(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>
                </div>
              )}

              {(!useWebcam && videoFile || useWebcam) && (
                <button
                  onClick={toggleDetection}
                  className={`px-6 py-3 rounded-lg font-semibold flex items-center justify-center gap-2 text-white ${
                    isDetecting
                      ? 'bg-red-500 hover:bg-red-600'
                      : 'bg-green-500 hover:bg-green-600'
                  }`}
                >
                  <Camera className="w-5 h-5" />
                  {isDetecting ? 'Stop Detection' : 'Start Detection'}
                </button>
              )}
            </div>
          )}
        </div>

        <div className="relative w-full">
          {useWebcam ? (
            <Webcam
              ref={webcamRef}
              className="rounded-lg shadow-xl w-full"
              style={{ display: 'block' }}
              width={1280}
              height={720}
              videoConstraints={{
                deviceId: selectedDeviceId
              }}
            />
          ) : (
            videoFile && (
              <video
                ref={videoRef}
                src={videoFile}
                className="rounded-lg shadow-xl w-full"
                controls={!isDetecting}
                style={{ display: 'block' }}
                width={1280}
                height={720}
                playsInline
              />
            )
          )}
          <canvas
            ref={canvasRef}
            className="absolute top-0 left-0 w-full h-full rounded-lg"
          />
        </div>

        {warning && (
          <div className="mt-6 bg-red-500 text-white p-4 rounded-lg flex items-center gap-3 animate-pulse">
            <AlertTriangle className="w-6 h-6" />
            <span className="font-semibold">
              WARNING: Obstacle detected on railway track!
            </span>
          </div>
        )}

        {!isDetecting && (
          <div className="mt-6 bg-gray-800 text-gray-300 p-6 rounded-lg">
            <h2 className="text-xl font-semibold mb-3">How to use:</h2>
            <ol className="list-decimal list-inside space-y-2">
              <li>Choose between webcam or video file input</li>
              <li>If using webcam, select your preferred camera from Settings</li>
              <li>Adjust FPS in Settings for optimal performance</li>
              <li>If using a video file, upload your video</li>
              <li>Click "Start Detection" to begin monitoring</li>
              <li>The system will automatically detect people, vehicles, and animals</li>
              <li>Red bounding boxes will highlight detected obstacles</li>
              <li>Warning alerts will appear when obstacles are detected</li>
              <li>Click "Stop Detection" to end monitoring</li>
            </ol>
          </div>
        )}
      </div>
    </div>
  );
};

export default ObjectDetection;