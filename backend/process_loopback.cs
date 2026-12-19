using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

namespace ProcessLoopback
{
    internal static class Program
    {
        private const string VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK = "VAD\\Process_Loopback";
        private const int AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1;
        private const int PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0;

        private const int AUDCLNT_SHAREMODE_SHARED = 0;
        private const uint AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000;
        private const uint AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000;
        private const uint AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000;
        private const uint AUDCLNT_BUFFERFLAGS_SILENT = 0x2;

        private static readonly Guid IID_IAudioClient = new Guid("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2");
        private static readonly Guid IID_IAudioCaptureClient = new Guid("C8ADBD64-E71E-48a0-A4DE-185C395CD317");
        private static readonly Guid IID_IAudioSessionManager2 = new Guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F");

        [StructLayout(LayoutKind.Sequential)]
        private struct AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS
        {
            public uint TargetProcessId;
            public int ProcessLoopbackMode;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct AUDIOCLIENT_ACTIVATION_PARAMS
        {
            public int ActivationType;
            public AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS ProcessLoopbackParams;
        }

        [StructLayout(LayoutKind.Explicit, Size = 24)]
        private struct PROPVARIANT_BLOB
        {
            [FieldOffset(0)] public ushort vt;
            [FieldOffset(2)] public ushort wReserved1;
            [FieldOffset(4)] public ushort wReserved2;
            [FieldOffset(6)] public ushort wReserved3;
            [FieldOffset(8)] public uint cbSize;
            [FieldOffset(16)] public IntPtr pBlobData;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct WAVEFORMATEX
        {
            public ushort wFormatTag;
            public ushort nChannels;
            public uint nSamplesPerSec;
            public uint nAvgBytesPerSec;
            public ushort nBlockAlign;
            public ushort wBitsPerSample;
            public ushort cbSize;
        }

        [ComImport, Guid("94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IAgileObject { }

        [ComImport, Guid("41D949AB-9862-444A-80F6-C261334DA5EB"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IActivateAudioInterfaceCompletionHandler
        {
            [PreserveSig]
            int ActivateCompleted(IActivateAudioInterfaceAsyncOperation activateOperation);
        }

        [ComImport, Guid("72A22D78-CDE4-431D-B8CC-843A71199B6D"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IActivateAudioInterfaceAsyncOperation
        {
            [PreserveSig]
            int GetActivateResult(out int activateResult, [MarshalAs(UnmanagedType.IUnknown)] out object activatedInterface);
        }

        [ComImport, Guid("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IAudioClient
        {
            [PreserveSig] int Initialize(int ShareMode, uint StreamFlags, long hnsBufferDuration, long hnsPeriodicity, ref WAVEFORMATEX pFormat, IntPtr AudioSessionGuid);
            [PreserveSig] int GetBufferSize(out uint pNumBufferFrames);
            [PreserveSig] int GetStreamLatency(out long phnsLatency);
            [PreserveSig] int GetCurrentPadding(out uint pNumPaddingFrames);
            [PreserveSig] int IsFormatSupported(int ShareMode, ref WAVEFORMATEX pFormat, IntPtr ppClosestMatch);
            [PreserveSig] int GetMixFormat(out IntPtr ppDeviceFormat);
            [PreserveSig] int GetDevicePeriod(out long phnsDefaultDevicePeriod, out long phnsMinimumDevicePeriod);
            [PreserveSig] int Start();
            [PreserveSig] int Stop();
            [PreserveSig] int Reset();
            [PreserveSig] int SetEventHandle(IntPtr eventHandle);
            [PreserveSig] int GetService(ref Guid riid, [MarshalAs(UnmanagedType.IUnknown)] out object ppv);
        }

        [ComImport, Guid("C8ADBD64-E71E-48a0-A4DE-185C395CD317"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IAudioCaptureClient
        {
            [PreserveSig] int GetBuffer(out IntPtr ppData, out uint pNumFramesToRead, out uint pdwFlags, out ulong pu64DevicePosition, out ulong pu64QPCPosition);
            [PreserveSig] int ReleaseBuffer(uint NumFramesRead);
            [PreserveSig] int GetNextPacketSize(out uint pNumFramesInNextPacket);
        }

        [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
        private class MMDeviceEnumerator { }

        [ComImport, Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IMMDeviceEnumerator
        {
            [PreserveSig] int EnumAudioEndpoints(int dataFlow, uint dwStateMask, out IMMDeviceCollection ppDevices);
            [PreserveSig] int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice ppEndpoint);
        }

        [ComImport, Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IMMDeviceCollection
        {
            [PreserveSig] int GetCount(out uint pcDevices);
            [PreserveSig] int Item(uint nDevice, out IMMDevice ppDevice);
        }

        [ComImport, Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IMMDevice
        {
            [PreserveSig] int Activate(ref Guid iid, uint dwClsCtx, IntPtr pActivationParams, [MarshalAs(UnmanagedType.IUnknown)] out object ppInterface);
        }

        [ComImport, Guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IAudioSessionManager2
        {
            [PreserveSig] int GetAudioSessionControl(IntPtr AudioSessionGuid, uint StreamFlags, out IntPtr SessionControl);
            [PreserveSig] int GetSimpleAudioVolume(IntPtr AudioSessionGuid, uint CrossProcessSession, out IntPtr AudioVolume);
            [PreserveSig] int GetSessionEnumerator(out IAudioSessionEnumerator SessionEnum);
        }

        [ComImport, Guid("E2F5BB11-0570-40CA-ACDD-3AA01277DEE8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IAudioSessionEnumerator
        {
            [PreserveSig] int GetCount(out int SessionCount);
            [PreserveSig] int GetSession(int SessionCount, out IAudioSessionControl Session);
        }

        [ComImport, Guid("F4B1A599-7266-4319-A8CA-E70ACB11E8CD"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IAudioSessionControl
        {
            [PreserveSig] int GetState(out int pRetVal);
            [PreserveSig] int GetDisplayName([MarshalAs(UnmanagedType.LPWStr)] out string pRetVal);
        }

        [ComImport, Guid("bfb7ff88-7239-4fc9-8fa2-07c950be9c6d"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IAudioSessionControl2
        {
            [PreserveSig] int GetState(out int pRetVal);
            [PreserveSig] int GetDisplayName([MarshalAs(UnmanagedType.LPWStr)] out string pRetVal);
            [PreserveSig] int SetDisplayName([MarshalAs(UnmanagedType.LPWStr)] string Value, ref Guid EventContext);
            [PreserveSig] int GetIconPath([MarshalAs(UnmanagedType.LPWStr)] out string pRetVal);
            [PreserveSig] int SetIconPath([MarshalAs(UnmanagedType.LPWStr)] string Value, ref Guid EventContext);
            [PreserveSig] int GetGroupingParam(out Guid pRetVal);
            [PreserveSig] int SetGroupingParam(ref Guid Override, ref Guid EventContext);
            [PreserveSig] int RegisterAudioSessionNotification(IntPtr NewNotifications);
            [PreserveSig] int UnregisterAudioSessionNotification(IntPtr NewNotifications);
            [PreserveSig] int GetSessionIdentifier([MarshalAs(UnmanagedType.LPWStr)] out string pRetVal);
            [PreserveSig] int GetSessionInstanceIdentifier([MarshalAs(UnmanagedType.LPWStr)] out string pRetVal);
            [PreserveSig] int GetProcessId(out uint pRetVal);
        }

        [DllImport("mmdevapi.dll", ExactSpelling = true, PreserveSig = true)]
        private static extern int ActivateAudioInterfaceAsync(
            [MarshalAs(UnmanagedType.LPWStr)] string deviceInterfacePath,
            ref Guid riid,
            IntPtr activationParams,
            IActivateAudioInterfaceCompletionHandler completionHandler,
            out IActivateAudioInterfaceAsyncOperation activationOperation);

        private sealed class CompletionHandler : IActivateAudioInterfaceCompletionHandler, IAgileObject
        {
            public readonly ManualResetEventSlim Done = new ManualResetEventSlim(false);
            public int ActivateHr = unchecked((int)0x80004005);
            public IAudioClient AudioClient;

            public int ActivateCompleted(IActivateAudioInterfaceAsyncOperation activateOperation)
            {
                try
                {
                    object iface;
                    int hr = activateOperation.GetActivateResult(out ActivateHr, out iface);
                    if (hr == 0 && ActivateHr == 0)
                        AudioClient = iface as IAudioClient;
                    else if (hr != 0)
                        ActivateHr = hr;
                }
                catch (Exception ex)
                {
                    ActivateHr = Marshal.GetHRForException(ex);
                }
                finally
                {
                    Done.Set();
                }
                return 0;
            }
        }

        private static string JsonEscape(string s)
        {
            if (string.IsNullOrEmpty(s)) return "";
            var sb = new StringBuilder(s.Length);
            foreach (char c in s)
            {
                if (c == '\\') sb.Append("\\\\");
                else if (c == '"') sb.Append("\\\"");
                else if (c == '\n') sb.Append("\\n");
                else if (c == '\r') sb.Append("\\r");
                else if (c >= 32) sb.Append(c);
            }
            return sb.ToString();
        }

        private sealed class SessionInfo
        {
            public uint Pid;
            public string Name;
            public string Title;
            public bool Active;
        }

        // Collect the sessions of one render endpoint into byPid. A process
        // counts as active when any of its sessions on any endpoint is.
        private static void CollectSessions(IMMDevice device, Dictionary<uint, SessionInfo> byPid)
        {
            object mgrObj;
            Guid iidMgr = IID_IAudioSessionManager2;
            int hr = device.Activate(ref iidMgr, 23, IntPtr.Zero, out mgrObj); // CLSCTX_ALL=23
            if (hr != 0 || mgrObj == null) return;
            var mgr = (IAudioSessionManager2)mgrObj;
            IAudioSessionEnumerator sessionEnum;
            if (mgr.GetSessionEnumerator(out sessionEnum) != 0 || sessionEnum == null) return;
            int count = 0;
            sessionEnum.GetCount(out count);

            for (int i = 0; i < count; i++)
            {
                IAudioSessionControl ctrl;
                if (sessionEnum.GetSession(i, out ctrl) != 0 || ctrl == null) continue;
                var ctrl2 = ctrl as IAudioSessionControl2;
                if (ctrl2 == null) continue;

                int stateVal = 0;
                ctrl2.GetState(out stateVal); // 0=Inactive, 1=Active, 2=Expired
                if (stateVal == 2) continue;

                uint pid = 0;
                ctrl2.GetProcessId(out pid);
                if (pid == 0) continue;

                SessionInfo info;
                if (byPid.TryGetValue(pid, out info))
                {
                    if (stateVal == 1) info.Active = true;
                    continue;
                }
                try
                {
                    var p = Process.GetProcessById((int)pid);
                    info = new SessionInfo
                    {
                        Pid = pid,
                        Name = p.ProcessName + ".exe",
                        Title = p.MainWindowTitle ?? "",
                        Active = stateVal == 1,
                    };
                }
                catch
                {
                    continue;
                }
                byPid[pid] = info;
            }
        }

        private static int ListAudioSessions()
        {
            var enumerator = (IMMDeviceEnumerator)new MMDeviceEnumerator();
            var byPid = new Dictionary<uint, SessionInfo>();

            // every active render endpoint, not just the default one: an app
            // routed to a headset or a second output has its session there
            // and was invisible to the picker
            IMMDeviceCollection devices;
            int hr = enumerator.EnumAudioEndpoints(0, 1, out devices); // eRender=0, DEVICE_STATE_ACTIVE=1
            uint deviceCount = 0;
            if (hr == 0 && devices != null) devices.GetCount(out deviceCount);
            for (uint d = 0; d < deviceCount; d++)
            {
                IMMDevice device;
                if (devices.Item(d, out device) != 0 || device == null) continue;
                try { CollectSessions(device, byPid); } catch { }
            }
            if (deviceCount == 0)
            {
                IMMDevice device;
                hr = enumerator.GetDefaultAudioEndpoint(0, 1, out device); // eRender=0, eMultimedia=1
                if (hr == 0 && device != null) CollectSessions(device, byPid);
            }

            var items = new List<string>();
            foreach (var s in byPid.Values)
            {
                items.Add(string.Format(
                    "{{\"pid\":{0},\"name\":\"{1}\",\"title\":\"{2}\",\"active\":{3}}}",
                    s.Pid, JsonEscape(s.Name), JsonEscape(s.Title), s.Active ? "true" : "false"));
            }

            Console.WriteLine("[" + string.Join(",", items) + "]");
            return 0;
        }

        private static int CaptureProcess(uint pid)
        {
            var actParams = new AUDIOCLIENT_ACTIVATION_PARAMS
            {
                ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
                ProcessLoopbackParams = new AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS
                {
                    TargetProcessId = pid,
                    ProcessLoopbackMode = PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
                }
            };

            IntPtr paramsPtr = Marshal.AllocHGlobal(Marshal.SizeOf(typeof(AUDIOCLIENT_ACTIVATION_PARAMS)));
            IntPtr propPtr = Marshal.AllocHGlobal(Marshal.SizeOf(typeof(PROPVARIANT_BLOB)));
            try
            {
                Marshal.StructureToPtr(actParams, paramsPtr, false);
                var prop = new PROPVARIANT_BLOB
                {
                    vt = 65, // VT_BLOB
                    cbSize = (uint)Marshal.SizeOf(typeof(AUDIOCLIENT_ACTIVATION_PARAMS)),
                    pBlobData = paramsPtr
                };
                Marshal.StructureToPtr(prop, propPtr, false);

                var handler = new CompletionHandler();
                Guid iid = IID_IAudioClient;
                IActivateAudioInterfaceAsyncOperation op;
                int hr = ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, ref iid, propPtr, handler, out op);
                if (hr != 0)
                {
                    Console.Error.WriteLine("ActivateAudioInterfaceAsync failed: 0x" + hr.ToString("X8"));
                    return 2;
                }

                handler.Done.Wait(5000);
                if (handler.ActivateHr != 0 || handler.AudioClient == null)
                {
                    Console.Error.WriteLine("ActivateCompleted failed: 0x" + handler.ActivateHr.ToString("X8"));
                    return 3;
                }

                var wfx = new WAVEFORMATEX
                {
                    wFormatTag = 3, // WAVE_FORMAT_IEEE_FLOAT
                    nChannels = 1,
                    nSamplesPerSec = 16000,
                    wBitsPerSample = 32,
                    nBlockAlign = 4,
                    nAvgBytesPerSec = 64000,
                    cbSize = 0
                };

                uint flags = AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
                hr = handler.AudioClient.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 2000000, 0, ref wfx, IntPtr.Zero);
                if (hr != 0)
                {
                    Console.Error.WriteLine("IAudioClient.Initialize failed: 0x" + hr.ToString("X8"));
                    return 4;
                }

                object capObj;
                Guid capIid = IID_IAudioCaptureClient;
                hr = handler.AudioClient.GetService(ref capIid, out capObj);
                if (hr != 0 || capObj == null)
                {
                    Console.Error.WriteLine("GetService(IAudioCaptureClient) failed: 0x" + hr.ToString("X8"));
                    return 5;
                }
                var cap = (IAudioCaptureClient)capObj;

                hr = handler.AudioClient.Start();
                if (hr != 0)
                {
                    Console.Error.WriteLine("IAudioClient.Start failed: 0x" + hr.ToString("X8"));
                    return 6;
                }

                Stream stdout = Console.OpenStandardOutput();
                byte[] scratch = new byte[65536];
                while (true)
                {
                    uint packetFrames = 0;
                    if (cap.GetNextPacketSize(out packetFrames) != 0) break;
                    if (packetFrames == 0)
                    {
                        Thread.Sleep(10);
                        continue;
                    }
                    while (packetFrames > 0)
                    {
                        IntPtr dataPtr;
                        uint framesRead, bufFlags;
                        ulong devPos, qpcPos;
                        if (cap.GetBuffer(out dataPtr, out framesRead, out bufFlags, out devPos, out qpcPos) != 0)
                            return 0;

                        int bytes = (int)(framesRead * 4);
                        if (bytes > scratch.Length) scratch = new byte[bytes];
                        if ((bufFlags & AUDCLNT_BUFFERFLAGS_SILENT) != 0)
                            Array.Clear(scratch, 0, bytes);
                        else
                            Marshal.Copy(dataPtr, scratch, 0, bytes);

                        cap.ReleaseBuffer(framesRead);
                        stdout.Write(scratch, 0, bytes);
                        stdout.Flush();

                        if (cap.GetNextPacketSize(out packetFrames) != 0) break;
                    }
                }
                return 0;
            }
            finally
            {
                Marshal.FreeHGlobal(propPtr);
                Marshal.FreeHGlobal(paramsPtr);
            }
        }

        [MTAThread]
        public static int Main(string[] args)
        {
            if (args.Length == 0 || args[0] == "--list")
                return ListAudioSessions();

            uint pid;
            if (!uint.TryParse(args[0], out pid) || pid == 0)
            {
                Console.Error.WriteLine("Usage: ProcessLoopback.exe [--list | <pid>]");
                return 1;
            }
            return CaptureProcess(pid);
        }
    }
}
