using Advanced_Combat_Tracker;
using Newtonsoft.Json.Linq;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;

namespace CraftZeroExtension.Events
{
    internal sealed class CraftEvents : IDisposable
    {
        // Constant FFXIV EventHandler ID for crafting (stable across patches without opcode tables).
        private const uint CraftingEventId = 0x000A0001u;
        private const int HeaderSize = 0x20;
        private const int MinPayloadSize = 0x2C; // >= 28B header + 4 * u32 params
        private const int MaxStoredEvents = 10;

        private readonly EventSource _ce;
        private readonly object _stateLock = new object();
        private readonly CancellationTokenSource _cts = new CancellationTokenSource();
        private readonly List<CraftZeroEvent> _recentEvents = new List<CraftZeroEvent>();

        private object _dataSubscription;
        private EventInfo _networkReceivedEvent;
        private Delegate _networkReceivedDelegate;
        private bool _subscribed;
        private long _packetCount;
        private ushort _lastOpcode;
        private CraftZeroEvent _lastEvent;

        public CraftEvents(EventSource eventSource)
        {
            _ce = eventSource;
            Attach();
        }

        private void Attach()
        {
            if (ActGlobals.oFormActMain == null)
            {
                return;
            }

            Task.Run(() =>
            {
                while (!_cts.IsCancellationRequested)
                {
                    try
                    {
                        var pluginData = ActGlobals.oFormActMain.ActPlugins
                            .FirstOrDefault(x => x.pluginObj?.GetType().ToString() == "FFXIV_ACT_Plugin.FFXIV_ACT_Plugin");
                        var plugin = pluginData?.pluginObj;

                        if (plugin != null && pluginData.lblPluginStatus.Text.IndexOf("Started", StringComparison.OrdinalIgnoreCase) >= 0)
                        {
                            lock (_stateLock)
                            {
                                if (_cts.IsCancellationRequested)
                                {
                                    return;
                                }
                                if (!_subscribed)
                                {
                                    var subProp = plugin.GetType().GetProperty("DataSubscription");
                                    var sub = subProp?.GetValue(plugin);
                                    var ev = sub?.GetType().GetEvent("NetworkReceived");
                                    var method = GetType().GetMethod(nameof(OnNetworkReceived), BindingFlags.Instance | BindingFlags.NonPublic);
                                    if (sub != null && ev != null && method != null)
                                    {
                                        var del = Delegate.CreateDelegate(ev.EventHandlerType, this, method);
                                        ev.RemoveEventHandler(sub, del);
                                        ev.AddEventHandler(sub, del);
                                        _dataSubscription = sub;
                                        _networkReceivedEvent = ev;
                                        _networkReceivedDelegate = del;
                                        _subscribed = true;
                                        _ce.LogInfo("Subscribed to FFXIV_ACT_Plugin NetworkReceived (zero-opcode EventId=0x000A0001 matcher).");
                                    }
                                    else
                                    {
                                        _ce.LogWarning("Could not locate DataSubscription.NetworkReceived via reflection.");
                                    }
                                }
                            }
                            return;
                        }
                    }
                    catch (Exception ex)
                    {
                        _ce.LogWarning($"Waiting for FFXIV_ACT_Plugin: {ex.Message}");
                    }

                    Thread.Sleep(2000);
                }
            }, _cts.Token);
        }

        private unsafe void OnNetworkReceived(string connection, long epoch, byte[] message)
        {
            if (message == null || message.Length < HeaderSize + MinPayloadSize)
            {
                return;
            }

            try
            {
                fixed (byte* ptr = message)
                {
                    var header = (ServerMessageHeader*)ptr;
                    byte* dataPtr = ptr + HeaderSize;
                    int payloadLen = message.Length - HeaderSize;

                    ulong actorId64 = *(ulong*)(dataPtr + 0x00);
                    uint eventId = *(uint*)(dataPtr + 0x08);
                    if (eventId != CraftingEventId || (uint)actorId64 != header->ActorID)
                    {
                        return;
                    }

                    ushort scene = *(ushort*)(dataPtr + 0x0C);
                    uint sceneFlags = *(uint*)(dataPtr + 0x10);

                    // Auto-detect params offset: pcap-ffxiv 7.x layout (0x1C) vs legacy 24B layout (0x18).
                    int paramsOffset = 0x1C;
                    byte paramSize = 0;

                    if (payloadLen >= 0x1C)
                    {
                        byte ps18 = dataPtr[0x18];
                        if (ps18 > 0 && dataPtr[0x19] == 0 && dataPtr[0x1A] == 0 && dataPtr[0x1B] == 0 && 0x1C + ps18 * 4 <= payloadLen)
                        {
                            paramsOffset = 0x1C;
                            paramSize = ps18;
                        }
                        else
                        {
                            byte ps14 = dataPtr[0x14];
                            if (ps14 > 0 && dataPtr[0x15] == 0 && dataPtr[0x16] == 0 && dataPtr[0x17] == 0 && 0x18 + ps14 * 4 <= payloadLen)
                            {
                                paramsOffset = 0x18;
                                paramSize = ps14;
                            }
                        }
                    }

                    int availableU32 = (payloadLen - paramsOffset) / 4;
                    if (availableU32 <= 0)
                    {
                        return;
                    }

                    int count = paramSize > 0 ? Math.Min(paramSize, availableU32) : availableU32;
                    count = Math.Min(count, 32);

                    var rawParams = new uint[count];
                    uint* pArgs = (uint*)(dataPtr + paramsOffset);
                    for (int i = 0; i < count; i++)
                    {
                        rawParams[i] = pArgs[i];
                    }

                    var evt = new CraftZeroEvent
                    {
                        epoch = epoch,
                        actorId = header->ActorID,
                        opcode = header->MessageType,
                        payloadLen = payloadLen,
                        paramsOffset = paramsOffset,
                        scene = scene,
                        sceneFlags = sceneFlags,
                        paramSize = paramSize,
                        rawParams = rawParams,
                    };

                    // Control packet (EventPlay4): paramSize <= 8 or < 16 uint32 args.
                    if (paramSize <= 8 && rawParams.Length < 16)
                    {
                        switch (rawParams[0])
                        {
                            case 2:
                                evt.kind = "start";
                                evt.recipeId = rawParams.Length > 1 ? rawParams[1] : 0;
                                evt.startingQuality = rawParams.Length > 2 ? rawParams[2] : 0;
                                break;
                            case 4:
                            case 6:
                                evt.kind = "end";
                                break;
                            case 1:
                                evt.kind = "cancel";
                                break;
                            default:
                                evt.kind = "control";
                                break;
                        }
                    }
                    else if (rawParams.Length >= 16)
                    {
                        // Step packet (EventPlay64).
                        evt.kind = "step";
                        evt.actionId = rawParams[4];
                        evt.step = rawParams[6];
                        evt.progress = rawParams[7];
                        evt.addedProgress = unchecked((int)rawParams[8]);
                        evt.quality = rawParams[9];
                        evt.addedQuality = unchecked((int)rawParams[10]);
                        evt.hqChance = rawParams[11];
                        evt.durability = unchecked((int)rawParams[12]);
                        evt.durabilityDelta = unchecked((int)rawParams[13]);
                        evt.rawCondition = rawParams[15];
                        evt.condition = (evt.rawCondition >= 1 && evt.rawCondition <= 11) ? (int)(evt.rawCondition - 1) : 0;
                        evt.flags = rawParams.Length > 16 ? rawParams[16] : 0;
                        evt.success = !(evt.durabilityDelta < 0 && evt.addedProgress == 0 && evt.addedQuality == 0);
                    }
                    else
                    {
                        evt.kind = "unknown";
                    }

                    lock (_stateLock)
                    {
                        _packetCount++;
                        _lastOpcode = header->MessageType;
                        _lastEvent = evt;
                        _recentEvents.Add(evt);
                        if (_recentEvents.Count > MaxStoredEvents)
                        {
                            _recentEvents.RemoveAt(0);
                        }
                    }

                    OnCraftZeroEvent(evt);
                }
            }
            catch (Exception ex)
            {
                _ce.LogError($"Parse error: {ex.Message}");
            }
        }

        [EventName("onCraftZeroEvent")]
        public void OnCraftZeroEvent(CraftZeroEvent evt)
        {
            _ce.DispatchToJS(evt);
        }

        public JObject GetSnapshot()
        {
            lock (_stateLock)
            {
                return new JObject
                {
                    ["loaded"] = true,
                    ["version"] = "1.0.0",
                    ["subscribed"] = _subscribed,
                    ["packetCount"] = _packetCount,
                    ["lastOpcode"] = _lastOpcode,
                    ["lastEvent"] = _lastEvent != null ? JObject.FromObject(_lastEvent) : null,
                    ["recentEvents"] = JArray.FromObject(_recentEvents),
                };
            }
        }

        public void Dispose()
        {
            _cts.Cancel();
            lock (_stateLock)
            {
                if (_dataSubscription != null && _networkReceivedEvent != null && _networkReceivedDelegate != null && _subscribed)
                {
                    try
                    {
                        _networkReceivedEvent.RemoveEventHandler(_dataSubscription, _networkReceivedDelegate);
                    }
                    catch
                    {
                        // Ignore during shutdown.
                    }
                    _subscribed = false;
                }
            }
            _cts.Dispose();
        }
    }

    public sealed class CraftZeroEvent : JSEvent
    {
        public string EventName() => "onCraftZeroEvent";

        public long epoch;
        public uint actorId;
        public ushort opcode;
        public int payloadLen;
        public int paramsOffset;
        public ushort scene;
        public uint sceneFlags;
        public byte paramSize;
        public string kind;

        // EventPlay4 (start/end/cancel) fields
        public uint recipeId;
        public uint startingQuality;

        // EventPlay64 (step) fields
        public uint actionId;
        public uint step;
        public uint progress;
        public int addedProgress;
        public uint quality;
        public int addedQuality;
        public uint hqChance;
        public int durability;
        public int durabilityDelta;
        public uint rawCondition;
        public int condition;
        public uint flags;
        public bool success;

        public uint[] rawParams;
    }
}
