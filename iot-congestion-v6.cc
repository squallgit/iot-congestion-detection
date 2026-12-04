
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/traffic-control-module.h"
#include "ns3/flow-monitor-module.h"

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("IoTCongestionV5");

constexpr uint32_t SENSOR_COUNT = 4;
constexpr double WINDOW_SECONDS = 5.0;
constexpr uint32_t WINDOW_COUNT = 12;
constexpr double START_TIME = 1.0;
constexpr double END_TIME = 61.0;
constexpr double BOTTLENECK_MBPS = 5.0;
constexpr uint16_t SERVER_PORT = 9000;

// Sampling interval for average FIFO queue occupancy
constexpr double SAMPLE_INTERVAL = 0.01;

struct WindowResult
{
    double start;
    double end;
    double offeredLoad;
    double throughput;
    double delayMs;
    double avgQueue;
    uint64_t drops;
    int congestion;
};

struct SimulationState
{
    std::array<Ptr<OnOffApplication>, SENSOR_COUNT> sensors;
    std::array<Ptr<UniformRandomVariable>, SENSOR_COUNT> randomRates;

    Ptr<QueueDisc> fifo;
    Ptr<FlowMonitor> monitor;
    Ptr<Ipv4FlowClassifier> classifier;

    uint32_t run = 1;
    uint32_t seed = 12345;

    double offeredLoad = 0.0;
    double queueSum = 0.0;
    uint64_t queueSamples = 0;

    uint64_t previousRxBytes = 0;
    uint64_t previousRxPackets = 0;
    uint64_t previousDrops = 0;
    Time previousDelay = Seconds(0);

    std::vector<WindowResult> results;
};

// Read cumulative FlowMonitor statistics for sensor traffic
void
ReadFlowStats(SimulationState* state,
              uint64_t& rxBytes,
              uint64_t& rxPackets,
              Time& delaySum)
{
    rxBytes = 0;
    rxPackets = 0;
    delaySum = Seconds(0);

    for (const auto& entry : state->monitor->GetFlowStats())
    {
        auto flow = state->classifier->FindFlow(entry.first);

        if (flow.protocol != 17 ||
            flow.destinationPort != SERVER_PORT)
        {
            continue;
        }

        rxBytes += entry.second.rxBytes;
        rxPackets += entry.second.rxPackets;
        delaySum += entry.second.delaySum;
    }
}

// Change the sensor rates at the start of each window
void
UpdateTraffic(SimulationState* state)
{
    state->offeredLoad = 0.0;

    for (uint32_t i = 0; i < SENSOR_COUNT; ++i)
    {
        double rateMbps = state->randomRates[i]->GetValue();
        state->offeredLoad += rateMbps;

        uint64_t rateBps =
            static_cast<uint64_t>(rateMbps * 1000000.0);

        state->sensors[i]->SetAttribute(
            "DataRate",
            DataRateValue(DataRate(rateBps))
        );
    }
}

// Sample queue occupancy every 10 milliseconds
void
SampleQueue(SimulationState* state)
{
    state->queueSum += state->fifo->GetNPackets();
    state->queueSamples++;

    double nextTime =
        Simulator::Now().GetSeconds() + SAMPLE_INTERVAL;

    if (nextTime < END_TIME)
    {
        Simulator::Schedule(
            Seconds(SAMPLE_INTERVAL),
            &SampleQueue,
            state
        );
    }
}

// Record one five-second measurement window
void
RecordWindow(SimulationState* state, uint32_t index)
{
    uint64_t rxBytes = 0;
    uint64_t rxPackets = 0;
    Time delaySum = Seconds(0);

    ReadFlowStats(state, rxBytes, rxPackets, delaySum);

    uint64_t windowBytes =
        rxBytes - state->previousRxBytes;

    uint64_t windowPackets =
        rxPackets - state->previousRxPackets;

    Time windowDelay =
        delaySum - state->previousDelay;

    uint64_t totalDrops =
        state->fifo->GetStats().nTotalDroppedPackets;

    uint64_t windowDrops =
        totalDrops - state->previousDrops;

    double throughputMbps =
        windowBytes * 8.0 /
        (WINDOW_SECONDS * 1000000.0);

    double avgDelayMs = 0.0;

    if (windowPackets > 0)
    {
        avgDelayMs =
            windowDelay.GetSeconds() * 1000.0 /
            windowPackets;
    }

    double avgQueue = 0.0;

    if (state->queueSamples > 0)
    {
        avgQueue =
            state->queueSum / state->queueSamples;
    }

    double start =
        START_TIME + index * WINDOW_SECONDS;

    double end = start + WINDOW_SECONDS;

    // Congestion label based on observed FIFO packet drops.
    // Do not use bottleneck_drops as an ML feature.
    int congestion = windowDrops > 0 ? 1 : 0;

    WindowResult result{
        start,
        end,
        state->offeredLoad,
        throughputMbps,
        avgDelayMs,
        avgQueue,
        windowDrops,
        congestion
    };

    state->results.push_back(result);

    std::cout << std::fixed << std::setprecision(3)
              << "Time " << start << "-" << end
              << " s | Load: " << state->offeredLoad
              << " Mbps | Throughput: " << throughputMbps
              << " Mbps | Delay: " << avgDelayMs
              << " ms | Avg queue: " << avgQueue
              << " packets | Drops: " << windowDrops
              << " | Congestion: " << congestion
              << "\n";

    state->previousRxBytes = rxBytes;
    state->previousRxPackets = rxPackets;
    state->previousDelay = delaySum;
    state->previousDrops = totalDrops;

    state->queueSum = 0.0;
    state->queueSamples = 0;
}

int
main(int argc, char* argv[])
{
    uint32_t seed = 12345;
    uint32_t run = 1;
    std::string csv = "iot_windows_v5.csv";

    CommandLine cmd(__FILE__);
    cmd.AddValue("seed", "Random seed", seed);
    cmd.AddValue("run", "Random run number", run);
    cmd.AddValue("csv", "CSV output filename", csv);
    cmd.Parse(argc, argv);

    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(run);

    SimulationState state;
    state.seed = seed;
    state.run = run;

    // Four sensors, one router, one server
    NodeContainer sensors;
    sensors.Create(SENSOR_COUNT);

    Ptr<Node> router = CreateObject<Node>();
    Ptr<Node> server = CreateObject<Node>();

    NodeContainer allNodes;
    allNodes.Add(sensors);
    allNodes.Add(router);
    allNodes.Add(server);

    InternetStackHelper internet;
    internet.Install(allNodes);

    // Fast sensor-to-router links
    PointToPointHelper access;
    access.SetDeviceAttribute(
        "DataRate", StringValue("100Mbps"));
    access.SetChannelAttribute(
        "Delay", StringValue("2ms"));

    // Shared 5 Mbps bottleneck
    PointToPointHelper bottleneck;
    bottleneck.SetDeviceAttribute(
        "DataRate", StringValue("5Mbps"));
    bottleneck.SetChannelAttribute(
        "Delay", StringValue("10ms"));

    // Device queue is separate from the traffic-control FIFO
    bottleneck.SetQueue(
        "ns3::DropTailQueue<Packet>",
        "MaxSize",
        StringValue("100p")
    );

    Ipv4AddressHelper address;

    for (uint32_t i = 0; i < SENSOR_COUNT; ++i)
    {
        NodeContainer pair(sensors.Get(i), router);
        NetDeviceContainer devices = access.Install(pair);

        std::string subnet =
            "10.1." + std::to_string(i + 1) + ".0";

        address.SetBase(
            Ipv4Address(subnet.c_str()),
            "255.255.255.0"
        );

        address.Assign(devices);
    }

    NodeContainer bottleneckPair(router, server);
    NetDeviceContainer bottleneckDevices =
        bottleneck.Install(bottleneckPair);

    // Install FIFO on the router's outgoing bottleneck device.
    // No Uninstall() is needed: this overrides the default
    // queue-disc choice before simulation initialization.
    TrafficControlHelper trafficControl;
    trafficControl.SetRootQueueDisc(
        "ns3::FifoQueueDisc",
        "MaxSize",
        StringValue("100p")
    );

    QueueDiscContainer queueDiscs =
        trafficControl.Install(bottleneckDevices.Get(0));

    state.fifo = queueDiscs.Get(0);

    address.SetBase(
        "10.1.5.0",
        "255.255.255.0"
    );

    Ipv4InterfaceContainer serverInterfaces =
        address.Assign(bottleneckDevices);



    Ipv4GlobalRoutingHelper::PopulateRoutingTables();



    // UDP receiver on the server
    PacketSinkHelper sink(
        "ns3::UdpSocketFactory",
        InetSocketAddress(
            Ipv4Address::GetAny(),
            SERVER_PORT
        )
    );

    ApplicationContainer sinkApp =
        sink.Install(server);

    sinkApp.Start(Seconds(0.0));
    sinkApp.Stop(Seconds(END_TIME + 1.0));

    // Sensor traffic ranges in Mbps
    const std::array<double, SENSOR_COUNT> minRates{
        0.1, 0.5, 0.5, 0.1
    };

    const std::array<double, SENSOR_COUNT> maxRates{
        0.3, 2.5, 3.0, 0.5
    };

    for (uint32_t i = 0; i < SENSOR_COUNT; ++i)
    {
        OnOffHelper sender(
            "ns3::UdpSocketFactory",
            InetSocketAddress(
                serverInterfaces.GetAddress(1),
                SERVER_PORT
            )
        );

        sender.SetAttribute(
            "DataRate",
            StringValue("1Mbps")
        );

        sender.SetAttribute(
            "PacketSize",
            UintegerValue(512)
        );

        sender.SetAttribute(
            "OnTime",
            StringValue(
                "ns3::ConstantRandomVariable[Constant=1]"
            )
        );

        sender.SetAttribute(
            "OffTime",
            StringValue(
                "ns3::ConstantRandomVariable[Constant=0]"
            )
        );

        ApplicationContainer app =
            sender.Install(sensors.Get(i));

        app.Start(Seconds(START_TIME));
        app.Stop(Seconds(END_TIME));

        state.sensors[i] =
            DynamicCast<OnOffApplication>(app.Get(0));

        state.randomRates[i] =
            CreateObject<UniformRandomVariable>();

        state.randomRates[i]->SetAttribute(
            "Min", DoubleValue(minRates[i]));

        state.randomRates[i]->SetAttribute(
            "Max", DoubleValue(maxRates[i]));

        state.randomRates[i]->SetStream(i + 1);
    }

    FlowMonitorHelper flowHelper;
    state.monitor = flowHelper.InstallAll();

    state.classifier =
        DynamicCast<Ipv4FlowClassifier>(
            flowHelper.GetClassifier()
        );

    // Schedule measurements just before the next rate change.
    // The 1-microsecond offset avoids boundary ambiguity.
    for (uint32_t i = 0; i < WINDOW_COUNT; ++i)
    {
        double start =
            START_TIME + i * WINDOW_SECONDS;

        double end = start + WINDOW_SECONDS;

        Simulator::Schedule(
            Seconds(start),
            &UpdateTraffic,
            &state
        );

        Simulator::Schedule(
            Seconds(end - 0.000001),
            &RecordWindow,
            &state,
            i
        );
    }

    Simulator::Schedule(
        Seconds(START_TIME),
        &SampleQueue,
        &state
    );

    Simulator::Stop(Seconds(END_TIME + 0.1));

    std::cout << "\n=== IoT Congestion Simulation v5 ===\n";
    std::cout << "Sensors: 4\n";
    std::cout << "Bottleneck: 5 Mbps\n";
    std::cout << "Queue disc: FIFO (100 packets)\n\n";

    Simulator::Run();

    std::cout << "\n=== Final FIFO Diagnostics ===\n";
    std::cout << "Total FIFO drops: "
              << state.fifo->GetStats().nTotalDroppedPackets
              << "\n";

    std::ofstream output(csv);

    if (!output)
    {
        std::cerr << "Cannot open CSV: " << csv << "\n";
        Simulator::Destroy();
        return 1;
    }

    output
        << "seed,run,window_start,window_end,"
        << "offered_load_mbps,throughput_mbps,"
        << "delay_ms,avg_queue_packets,"
        << "bottleneck_drops,congestion\n";

    output << std::fixed << std::setprecision(6);

    for (const auto& result : state.results)
    {
        output
            << seed << ","
            << run << ","
            << result.start << ","
            << result.end << ","
            << result.offeredLoad << ","
            << result.throughput << ","
            << result.delayMs << ","
            << result.avgQueue << ","
            << result.drops << ","
            << result.congestion << "\n";
    }

    output.close();

    std::cout << "\nResults saved to: " << csv << "\n";
    std::cout << "Measurement windows: "
              << state.results.size() << "\n";

    Simulator::Destroy();
    return 0;
}
